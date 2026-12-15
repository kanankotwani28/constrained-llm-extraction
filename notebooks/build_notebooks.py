"""Generates the Colab notebooks (python notebooks/build_notebooks.py). Each notebook is independent:
it mounts Drive, enters the repo stored ON Drive (so data, checkpoints, predictions and metrics
persist across runtime disconnects), validates the environment, runs a smoke test, then the phase.
"""

import json
from pathlib import Path

HERE = Path(__file__).parent

SETUP = r'''# --- Session setup (run every time the runtime starts) ---------------------------------------
from google.colab import drive
drive.mount('/content/drive')
import os, subprocess
DRIVE = '/content/drive/MyDrive/sce'                  # everything persistent lives here
REPO = f'{DRIVE}/schema-constrained-extraction'       # repo kept on Drive => results survive disconnects
REPO_URL = 'https://github.com/<your-user>/schema-constrained-extraction.git'  # <- edit once
os.makedirs(DRIVE, exist_ok=True)
if not os.path.exists(REPO):
    subprocess.run(['git', 'clone', REPO_URL, REPO], check=True)
os.chdir(REPO)
os.environ['HF_HOME'] = '/content/hf_cache'           # model weights re-download fast; keep off Drive
!bash scripts/setup.sh --gpu
'''


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


def notebook(cells):
    return {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
            "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                         "kernelspec": {"name": "python3", "display_name": "Python 3"},
                         "language_info": {"name": "python"}}}


NOTEBOOKS = {
    "01_data_preparation": [
        md("""# 01 · Data preparation (CPU runtime is enough)
**Objective:** MAVE labels + product text → cleaned, deduplicated, near-duplicate-grouped splits of exactly
30,000 / 3,000 / 5,000 products, immutable manifests, train-only schemas, EDA.

**Text source (configs/data.yaml `source`):** `amazon2023` (default) streams the *public* Amazon Reviews 2023
metadata and re-locates MAVE's evidence in it, so no access form is needed. Results are on "MAVE labels re-aligned to
Amazon Reviews 2023", not canonical MAVE (docs/DATA_2023.md). It streams every 2023 category file that holds candidate
products, likely most of the ~120 GB in total, but only matching rows (a few hundred MB) are kept on disk.
Time depends on bandwidth (expect a few hours on Colab). The run resumes per category file after a disconnect."""),
        code(SETUP.replace("!bash scripts/setup.sh --gpu", "!bash scripts/setup.sh")),
        code("""# Smoke test of the data code on synthetic fixtures (seconds)
!python -m pytest -q tests/test_preprocessing.py tests/test_align2023.py tests/test_schema.py"""),
        code("""!bash scripts/download_data.sh                 # MAVE labels (~1 GB, resumable)
!python -m src.preprocessing select-candidates"""),
        code("""# Amazon Reviews 2023: id -> category map, then only the needed category files (resumable per file)
!python -m src.align2023 locate-categories
!python -m src.align2023 fetch-meta
!python -m src.align2023 align                 # -> data/raw/reproduce/ + align_stats.json"""),
        code("""!python -m src.preprocessing build       # dedupe, near-dup clusters, exact split sizes, manifests
!python -m src.schema_builder            # schemas from TRAIN only
!python -m src.eda"""),
        code("""from IPython.display import Markdown
print(open('data/raw/reproduce/align_stats.json').read())
print(open('data/manifests/build_summary.json').read())
Markdown(open('results/eda/eda_report.md').read())"""),
    ],
    "02_baseline": [
        md("""# 02 · Zero-shot baseline (T4)
Base Qwen2.5-1.5B-Instruct, 4-bit NF4 + double quant, free-form greedy. Prompt selected on **validation only**,
then frozen. Raw outputs are scored without any repair. Est. GPU: ~1 h."""),
        code(SETUP),
        code("""# smoke test: 20 validation examples
!python experiments/run_baseline.py --split validation --limit 20 --run-name smoke_base"""),
        code("""# prompt selection on 500 validation listings -> results/metrics/prompt_selection.json
!python experiments/run_baseline.py --split validation --select-prompt --limit 500"""),
        md("Freeze the selected version in `configs/baseline.yaml` (`prompt.version`) and commit it **before** any test run."),
        code("""!python experiments/run_constrained.py --config configs/baseline.yaml --name base --split validation --modes freeform
import json; m = json.load(open('results/metrics/base_freeform__validation.json'))
{k: m[k] for k in ['schema_validity', 'schema_valid_count', 'n_examples', 'field_accuracy', 'micro_f1', 'parse_validity_lenient']}"""),
    ],
    "03_constrained_decoding": [
        md("""# 03 · Grammar-constrained decoding (T4)
Same weights, prompts, examples, `max_new_tokens`, batching; only the XGrammar logit mask differs.
Paired bootstrap of the difference. Est. GPU: ~1 h."""),
        code(SETUP),
        code("!python -m pytest -q tests/test_constrained_decoder.py tests/test_xgrammar_api.py"),
        code("""!python experiments/run_constrained.py --config configs/baseline.yaml --name base --split validation
import json; print(json.dumps(json.load(open('results/metrics/base_constrained_vs_freeform__validation.json')), indent=2))"""),
    ],
    "04_qlora_training": [
        md("""# 04 · QLoRA fine-tuning (T4, resumable)
r=16, α=32, dropout 0.05, lr 2e-4, 3 epochs, effective batch 32, paged AdamW 8-bit, fp16, gradient checkpointing.
Checkpoints go to Drive every 200 steps; re-running the training cell resumes. Est. GPU: 10–15 h over several sessions."""),
        code(SETUP),
        code("""# smoke test: 20 optimizer steps on 200 examples (also prints VRAM)
!python -m src.train --set training.max_steps=20 --set training.train_subset=200 --set training.eval_steps=10 \\
    --set training.save_steps=10 --set output_dir=checkpoints/smoke"""),
        code("""# Full run (attention + gate + up at r=16, 0.884% trainable). Re-run this cell after a disconnect.
!python -m src.train --set output_dir=checkpoints/qlora_final \\
    --set 'lora.target_modules=[q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj]'"""),
        code("""# optional: re-rank saved checkpoints by generation-based validation accuracy (500 listings)
!python -m src.train --set output_dir=checkpoints/qlora_final --select-by-generation 500
!python -m src.plots"""),
    ],
    "05_ablation": [
        md("""# 05 · Controlled LoRA ablation (T4, staged, resumable)
Stage 1: 7 one-factor-at-a-time arms on a fixed 6k subset × 1 epoch (rank 8/16/32; α 16/32/64; modules).
Stage 2: anchor, attention-only and best other arm on full data at a matched 1-epoch budget.
Stage 3: extra seeds for attention-only vs attention+MLP. Est. GPU: ~7 h + ~14 h (+ ~9 h seeds)."""),
        code(SETUP),
        code("!python -m src.lora_math   # exact trainable-parameter table"),
        code("!python experiments/run_ablation.py --stage 1 --ckpt-root checkpoints/ablation"),
        code("!python experiments/run_ablation.py --stage 2 --ckpt-root checkpoints/ablation"),
        code("!python experiments/run_ablation.py --stage 3 --ckpt-root checkpoints/ablation"),
        code("""import pandas as pd
pd.read_csv('results/metrics/ablation_stage1.csv')"""),
    ],
    "06_beam_search": [
        md("""# 06 · Constrained beam search + error analysis (T4, validation only)
Fine-tuned checkpoint in free-form / constrained greedy / constrained beam (w = 1, 2, 4, 8), then token-level
tracing, log-prob comparison and forced-prefix counterfactuals. Est. GPU: ~8–10 h."""),
        code(SETUP),
        code("""ADAPTER = 'checkpoints/qlora_final/adapter_best'
!python -m pytest -q tests/test_beam_search.py tests/test_error_analysis.py"""),
        code("""!python experiments/run_constrained.py --name ft --adapter {ADAPTER} --split validation
!python experiments/run_beam_search.py --name ft --adapter {ADAPTER} --widths 1,2,4,8"""),
        code("""!python experiments/error_analysis.py --name ft --adapter {ADAPTER} --max-cases 300 --compare-fp16
from IPython.display import Markdown
Markdown(open('results/error_analysis/ft_examples.md').read())"""),
    ],
    "07_decoder_validation": [
        md("""# 07 · From-scratch decoder: numerical parity (T4, FP32)
Custom RMSNorm / GQA / RoPE / SwiGLU / KV cache vs the official HF implementation with identical FP32 weights
(shared storage), tokens, positions and masks; TF32 off (T4 has none anyway). Est. GPU: ~0.5 h."""),
        code(SETUP),
        code("!python -m pytest -q tests/test_rope.py tests/test_attention.py tests/test_cache.py tests/test_logits.py"),
        code("""!python experiments/compare_logits.py                                         # base model
!python experiments/compare_logits.py --adapter checkpoints/qlora_final/adapter_best --tag ft   # merged LoRA"""),
    ],
    "08_final_benchmark": [
        md("""# 08 · Final held-out benchmark (run ONCE, after every choice is frozen on validation)
Evaluates the frozen plan in `configs/final.yaml` on exactly 5,000 test listings, with paired bootstrap
comparisons, then rebuilds plots, `results/RESULTS.md` and measured-only resume bullets. Est. GPU: ~8 h."""),
        code(SETUP),
        code("""ATTN = 'checkpoints/ablation/stage2/r16_a32_attn_s42/adapter_best'
FINAL = 'checkpoints/qlora_final/adapter_best'
!python experiments/run_final.py --set-adapter CHECKPOINT_ATTN_R16={ATTN} --set-adapter CHECKPOINT_ATTN_MLP_R16={FINAL} --confirm-final"""),
        code("""!python experiments/make_report.py
from IPython.display import Markdown
Markdown(open('results/RESULTS.md').read())"""),
    ],
}

if __name__ == "__main__":
    for name, cells in NOTEBOOKS.items():
        (HERE / f"{name}.ipynb").write_text(json.dumps(notebook(cells), indent=1), encoding="utf-8")
        print("wrote", name)
