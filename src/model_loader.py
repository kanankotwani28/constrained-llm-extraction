"""Model / tokenizer loading with provenance (resolved Hub commit sha, quantisation, adapter)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from src.utils import get_logger

log = get_logger("model_loader")


def resolve_revision(model_id: str, revision: str | None) -> str | None:
    """Pin a moving ref (None/'main') to its commit sha for run provenance; offline-safe."""
    if revision and len(revision) == 40:
        return revision
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(model_id, revision=revision).sha
    except Exception as e:  # noqa: BLE001
        log.warning("could not resolve revision for %s: %s", model_id, e)
        return revision


def load_tokenizer(model_id: str, revision: str | None = None):
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    tok.padding_side = "left"  # generation; the SFT collator pads right itself
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def bnb_config(q: dict):
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=q.get("load_in_4bit", True),
        bnb_4bit_quant_type=q.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_use_double_quant=q.get("bnb_4bit_use_double_quant", True),
        bnb_4bit_compute_dtype=getattr(torch, q.get("bnb_4bit_compute_dtype", "float16")),
    )


def load_model(model_cfg: dict, adapter_path: str | Path | None = None, device: str | None = None,
               quantize: bool | None = None, dtype: torch.dtype | None = None) -> tuple[Any, Any, dict]:
    """Returns (model, tokenizer, provenance). 4-bit NF4 on CUDA by default; full precision on CPU."""
    model_id = model_cfg["name"]
    revision = resolve_revision(model_id, model_cfg.get("revision"))
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    quantize = (device == "cuda") if quantize is None else quantize
    tok = load_tokenizer(model_id, revision)
    kwargs: dict[str, Any] = {"revision": revision}
    if quantize:
        kwargs["quantization_config"] = bnb_config(model_cfg.get("quantization", {}))
        kwargs["device_map"] = {"": 0}
        kwargs["dtype"] = torch.float16
    else:
        kwargs["dtype"] = dtype or (torch.float16 if device == "cuda" else torch.float32)
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if not quantize:
        model.to(device)
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()
    prov = {"model_id": model_id, "revision": revision, "quantized_4bit": quantize,
            "dtype": str(kwargs["dtype"]), "adapter": str(adapter_path) if adapter_path else None,
            "device": device, "vocab_size": AutoConfig.from_pretrained(model_id, revision=revision).vocab_size}
    return model, tok, prov
