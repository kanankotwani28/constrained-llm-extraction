"""Interactive demo (Gradio).

  python app/demo.py                                  # base model only
  SCE_ADAPTER=/path/to/adapter_best python app/demo.py --share   # + fine-tuned option (e.g. on Colab)

Pick a category and attributes, paste product text, choose model and decoding mode, and compare
free-form / constrained greedy / constrained beam outputs with schema validation and latency.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gradio as gr  # noqa: E402
import torch  # noqa: E402

from src.beam_search import beam_search_batch  # noqa: E402
from src.constrained_decoder import GrammarCache, generate_batch  # noqa: E402
from src.dataset import encode_prompt  # noqa: E402
from src.evaluation import parse_output, schema_errors  # noqa: E402
from src.model_loader import load_model  # noqa: E402
from src.prompts import build_messages  # noqa: E402
from src.schema_builder import example_schema  # noqa: E402
from src.utils import load_config  # noqa: E402

CFG = load_config(ROOT / "configs" / "qlora.yaml")
REG_PATH = ROOT / CFG["data"]["schema_dir"] / "registry.json"
REGISTRY = json.loads(REG_PATH.read_text()) if REG_PATH.exists() else {
    "max_items_cap": 4, "global": {}, "categories": {"Shoes": {"Color": {"max_items": 2}, "Material": {"max_items": 2}}}}
MODES = ["free-form greedy", "constrained greedy", "constrained beam (w=4)"]
EXAMPLE = ("Title: Clarks Women's Breeze Sea Flip Flop, Navy Synthetic, 8 M US\n"
           "Feature: Synthetic upper with a soft textile lining\nDescription: A lightweight navy sandal for summer.")


@lru_cache(maxsize=2)
def get_model(which: str):
    adapter = os.environ.get("SCE_ADAPTER") if which == "fine-tuned (QLoRA)" else None
    if which == "fine-tuned (QLoRA)" and not adapter:
        raise gr.Error("set SCE_ADAPTER=<adapter dir> to enable the fine-tuned model")
    model, tok, prov = load_model(CFG["model"], adapter_path=adapter)
    return model, tok, GrammarCache(tok, prov["vocab_size"])


def attributes_for(category: str):
    keys = sorted(REGISTRY["categories"].get(category, {}))
    return gr.update(choices=keys, value=keys[:2])


def schema_for(category: str, keys: list[str]) -> str:
    return json.dumps(example_schema(REGISTRY, category, keys or []), indent=2)


def run_one(text, category, keys, which, mode):
    if not keys:
        raise gr.Error("select at least one attribute")
    model, tok, grammar = get_model(which)
    schema = example_schema(REGISTRY, category, keys)
    prompt = encode_prompt(tok, build_messages(category, keys, schema, text, CFG["prompt"]["version"]))
    t0 = time.perf_counter()
    if mode == MODES[0]:
        out = generate_batch(model, tok, [prompt], None, None, CFG["generation"]["max_new_tokens"])[0]
    elif mode == MODES[1]:
        out = generate_batch(model, tok, [prompt], [schema], grammar, CFG["generation"]["max_new_tokens"])[0]
    else:
        out = beam_search_batch(model, tok, [prompt], [schema], grammar, 4, CFG["generation"]["max_new_tokens"])[0]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    obj, err = parse_output(out["raw_output"])
    errs = [err] if err else schema_errors(obj, schema)
    status = "valid" if not errs else "INVALID: " + "; ".join(errs[:3])
    return out["raw_output"], status, f"{dt:.2f} s, {out['n_generated_tokens']} tokens"


def compare_all(text, category, keys, which):
    rows = []
    for mode in MODES:
        raw, status, lat = run_one(text, category, keys, which, mode)
        rows.append([mode, raw, status, lat])
    return rows


def build_ui() -> gr.Blocks:
    cats = sorted(REGISTRY["categories"])
    first = "Shoes" if "Shoes" in cats else cats[0]
    with gr.Blocks(title="Schema-constrained attribute extraction") as ui:
        gr.Markdown("## Schema-constrained product attribute extraction\nQwen2.5-1.5B-Instruct (4-bit) + XGrammar")
        with gr.Row():
            with gr.Column(scale=3):
                text = gr.Textbox(label="Product text", lines=8, value=EXAMPLE)
                with gr.Row():
                    category = gr.Dropdown(cats, value=first, label="Category")
                    keys = gr.Dropdown(sorted(REGISTRY["categories"][first]), multiselect=True,
                                       value=sorted(REGISTRY["categories"][first])[:2], label="Attributes")
                with gr.Row():
                    which = gr.Radio(["base", "fine-tuned (QLoRA)"], value="base", label="Model")
                    mode = gr.Radio(MODES, value=MODES[1], label="Decoding")
                with gr.Row():
                    go = gr.Button("Extract", variant="primary")
                    cmp_btn = gr.Button("Compare all decoding modes")
            with gr.Column(scale=2):
                schema = gr.Code(label="JSON schema", language="json", value=schema_for(first, sorted(REGISTRY["categories"][first])[:2]))
        out = gr.Code(label="Extracted JSON (raw model output)", language="json")
        with gr.Row():
            status = gr.Textbox(label="Schema validation")
            latency = gr.Textbox(label="Latency")
        table = gr.Dataframe(headers=["mode", "output", "validation", "latency"], label="Comparison", wrap=True)
        category.change(attributes_for, category, keys)
        for comp in (category, keys):
            comp.change(schema_for, [category, keys], schema)
        go.click(run_one, [text, category, keys, which, mode], [out, status, latency])
        cmp_btn.click(compare_all, [text, category, keys, which], table)
    return ui


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--check", action="store_true", help="build the UI without launching (CI smoke test)")
    a = ap.parse_args()
    ui = build_ui()
    if not a.check:
        ui.launch(share=a.share)
