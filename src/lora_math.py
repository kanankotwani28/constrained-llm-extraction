"""Exact parameter accounting for Qwen2-family models and LoRA adapters.

Derived purely from the model config, so it runs without downloading weights.
Verified against PEFT in tests/test_lora_math.py.

LoRA on a linear layer W in R^{out x in} adds A in R^{r x in} and B in R^{out x r}:
    trainable = r * (in + out)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Iterable

ATTENTION_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_MODULES = ("gate_proj", "up_proj", "down_proj")
ALL_MODULES = ATTENTION_MODULES + MLP_MODULES


@dataclass(frozen=True)
class Qwen2Dims:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    vocab_size: int
    tie_word_embeddings: bool
    head_dim: int | None = None

    @classmethod
    def from_config(cls, cfg: dict) -> "Qwen2Dims":
        return cls(
            hidden_size=cfg["hidden_size"],
            intermediate_size=cfg["intermediate_size"],
            num_hidden_layers=cfg["num_hidden_layers"],
            num_attention_heads=cfg["num_attention_heads"],
            num_key_value_heads=cfg["num_key_value_heads"],
            vocab_size=cfg["vocab_size"],
            tie_word_embeddings=cfg.get("tie_word_embeddings", False),
            head_dim=cfg.get("head_dim"),
        )

    @property
    def hd(self) -> int:
        return self.head_dim or self.hidden_size // self.num_attention_heads

    def linear_shapes(self) -> dict[str, tuple[int, int]]:
        """(in_features, out_features) of every projection in one decoder layer."""
        h, i, hd = self.hidden_size, self.intermediate_size, self.hd
        q_out, kv_out = self.num_attention_heads * hd, self.num_key_value_heads * hd
        return {
            "q_proj": (h, q_out),
            "k_proj": (h, kv_out),
            "v_proj": (h, kv_out),
            "o_proj": (q_out, h),
            "gate_proj": (h, i),
            "up_proj": (h, i),
            "down_proj": (i, h),
        }


# Qwen/Qwen2.5-1.5B-Instruct config.json (fetched from the Hub, Phase 1).
QWEN25_15B = Qwen2Dims(
    hidden_size=1536,
    intermediate_size=8960,
    num_hidden_layers=28,
    num_attention_heads=12,
    num_key_value_heads=2,
    vocab_size=151936,
    tie_word_embeddings=True,
)


def base_param_count(d: Qwen2Dims) -> int:
    """Total parameters of Qwen2ForCausalLM (q/k/v carry biases, o/MLP do not)."""
    shapes = d.linear_shapes()
    per_layer = sum(i * o for i, o in shapes.values())
    per_layer += shapes["q_proj"][1] + shapes["k_proj"][1] + shapes["v_proj"][1]  # biases
    per_layer += 2 * d.hidden_size  # input + post-attention RMSNorm
    embed = d.vocab_size * d.hidden_size
    lm_head = 0 if d.tie_word_embeddings else embed
    return embed + lm_head + d.num_hidden_layers * per_layer + d.hidden_size  # + final norm


def lora_param_count(
    d: Qwen2Dims, rank: int, target_modules: Iterable[str], layers: Iterable[int] | None = None
) -> int:
    shapes = d.linear_shapes()
    targets = list(target_modules)
    unknown = set(targets) - set(shapes)
    if unknown:
        raise ValueError(f"Unknown target modules: {sorted(unknown)}")
    n_layers = d.num_hidden_layers if layers is None else len(list(layers))
    return n_layers * sum(rank * (shapes[m][0] + shapes[m][1]) for m in targets)


def trainable_fraction(d: Qwen2Dims, n_lora: int) -> float:
    """Same denominator as PEFT's print_trainable_parameters: base + adapter params."""
    return n_lora / (base_param_count(d) + n_lora)


CANDIDATE_CONFIGS: dict[str, tuple[str, ...]] = {
    "attn": ATTENTION_MODULES,
    "attn+mlp(all)": ALL_MODULES,
    "attn+gate+up": ATTENTION_MODULES + ("gate_proj", "up_proj"),
    "attn+up+down": ATTENTION_MODULES + ("up_proj", "down_proj"),
    "attn+down": ATTENTION_MODULES + ("down_proj",),
    "qv+mlp(all)": ("q_proj", "v_proj") + MLP_MODULES,
}


def table(d: Qwen2Dims = QWEN25_15B, ranks: Iterable[int] = (8, 16, 32)) -> list[dict]:
    rows = []
    for name, mods in CANDIDATE_CONFIGS.items():
        for r in ranks:
            n = lora_param_count(d, r, mods)
            rows.append(
                {"config": name, "rank": r, "modules": list(mods), "trainable": n,
                 "pct": round(100 * trainable_fraction(d, n), 4)}
            )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", action="store_true", help="emit JSON instead of a text table")
    args = ap.parse_args()
    rows = table()
    if args.json:
        print(json.dumps({"base_params": base_param_count(QWEN25_15B), "rows": rows}, indent=2))
        return
    print(f"Base params: {base_param_count(QWEN25_15B):,}")
    print(f"{'config':<16}{'rank':>5}{'trainable':>14}{'pct':>9}")
    for row in rows:
        print(f"{row['config']:<16}{row['rank']:>5}{row['trainable']:>14,}{row['pct']:>8.3f}%")


if __name__ == "__main__":
    main()
