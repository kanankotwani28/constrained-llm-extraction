# Schema-Constrained Attribute Extraction from Product Text

Give a small language model a product listing and a JSON schema, and get back attributes that **always** match the schema.

This project extracts product attributes with a 4-bit Qwen2.5-1.5B-Instruct model. It measures how much of the
problem can be solved by constraining the decoder, and how much needs fine-tuning. Labels come from Google's
[MAVE](https://github.com/google-research-datasets/MAVE) dataset and product text from Amazon Reviews 2023.

> **Status: in progress.** Data pipeline, base-model evaluation and base-model decoder parity are done.
> QLoRA training has started but is not finished. The ablation, beam search, error analysis and final test run are still to come.

## Results so far

Base model, no fine-tuning, on all 3,000 **validation** listings. Both runs use the same prompt and greedy decoding.

| Metric | Free-form | Grammar-constrained | Difference (95% CI) |
|---|---:|---:|---:|
| Schema validity (strict) | 20.1% | **100.0%** | +79.9 pts [78.5, 81.3] |
| Field accuracy | 7.3% | **26.6%** | +19.4 pts [18.1, 20.7] |
| Micro-F1 | 0.098 | **0.214** | not computed |
| Truncated outputs | 1.8% | **0.0%** | not computed |

Confidence intervals are from a paired bootstrap over listings.

**How to read these numbers**

- **The strict free-form score is low mainly because of formatting.** The model often wraps its JSON in a Markdown code
  fence, which the strict rule rejects. On a 500-listing validation sample, validity was 12.8% strict and 79.6% after
  removing the fence.
- **Constraining guarantees structure, not correctness.** 26.6% field accuracy is still low. Fine-tuning is meant to address that.
- **These are validation results.** The 5,000-listing test set is reserved for one final run.

### From-scratch decoder vs Hugging Face

Real Qwen2.5-1.5B-Instruct weights, FP32 on CPU, sequence lengths 31 to 618:

| Reference | Max absolute logit difference |
|---|---:|
| Eager attention | **0.0** |
| SDPA attention | **9.97e-5** |

The top-1 token always agreed, and greedy generations were token-identical on 4 of 4 prompts.

### Progress

| Stage | Status |
|---|---|
| Data pipeline, splits, schemas, EDA | Done |
| Prompt selection and base free-form vs constrained | Done (validation) |
| From-scratch decoder parity, base model | Done |
| QLoRA fine-tuning | In progress |
| LoRA rank / alpha / target-module ablation | Code ready, not run |
| Constrained beam search and error analysis | Code ready, not run |
| Decoder parity, fine-tuned model | Code ready, not run |
| Final test benchmark | Code ready, not run |

## How it works

1. **Schema.** Each product category gets a JSON schema of allowed attributes, built from training data only. An attribute is
   a short list of strings, or `null` when the listing does not mention it.
2. **Constrained decoding.** [XGrammar](https://github.com/mlc-ai/xgrammar) compiles the schema into a grammar. At every step,
   tokens that would break the grammar are masked out before the next token is chosen.
3. **Fine-tuning.** QLoRA trains a small adapter (r=16, 13.8M parameters, 0.88% of the model) on 30,000 listings.
4. **Evaluation.** Outputs are scored without repair, and every failure counts against the model.

Also included:

- **Constrained beam search** with separate grammar state per beam and KV-cache reordering
- **A from-scratch Qwen2 decoder** with RMSNorm, grouped-query attention, RoPE, SwiGLU and a KV cache
- **Token-level error analysis** that compares constrained and free-form decoding

## Architecture

```mermaid
flowchart TD
    subgraph Data
        A[MAVE labels] --> C[Align to Amazon Reviews 2023 text]
        B[Product text] --> C
        C --> D[Splits and category schemas]
    end
    subgraph Training
        D --> E[QLoRA adapter on Qwen2.5-1.5B]
    end
    subgraph Inference
        F[Listing + JSON schema] --> G[Prompt]
        G --> H[4-bit model]
        E -.-> H
        H --> I[XGrammar masks illegal tokens]
        I -->|next token| H
        I --> J[Valid JSON]
    end
    J --> K[Scoring, no repair]
```

## Data

MAVE publishes labels but not product text, so `src/align2023.py` finds each labelled value in the public
[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) metadata. The results are therefore on **MAVE labels re-aligned
to 2023 text** and are not directly comparable with published MAVE scores.

| | |
|---|---:|
| Products after merging | 126,550 |
| Labelled values found in the 2023 text | 90.9% |
| Category schemas | 975 |
| Distinct attributes | 494 |
| Train / validation / test | 30,000 / 3,000 / 5,000 |

Near-duplicate products are kept in the same split to prevent leakage. See [docs/DATA_2023.md](docs/DATA_2023.md) for the method and filters.

## Quick start

```bash
bash scripts/setup.sh                  # install pinned packages and check the environment (add --gpu on a GPU machine)
python -m pytest                       # CPU test suite
python experiments/compare_logits.py   # from-scratch decoder vs Hugging Face (about 16 GB RAM)
python app/demo.py                     # Gradio demo with the base model
```

To demo a fine-tuned model, set `SCE_ADAPTER` to the adapter folder.

## Reproducing the experiments

Run the stages in order:

```bash
bash scripts/run_pipeline.sh data      # then: baseline, train, ablation, decode, analysis, final, report
```

Or use `notebooks/01` to `08` on Colab, which keep the repo on Google Drive so that progress survives a disconnect.

| Stage | Entry point |
|---|---|
| Data | `src/preprocessing.py`, `src/align2023.py`, `src/schema_builder.py`, `src/eda.py` |
| Baseline and prompt selection | `experiments/run_baseline.py` |
| Free-form vs constrained | `experiments/run_constrained.py` |
| QLoRA training | `src/train.py` |
| Ablation | `experiments/run_ablation.py` |
| Beam search | `experiments/run_beam_search.py` |
| Error analysis | `experiments/error_analysis.py` |
| Decoder parity | `experiments/compare_logits.py` |
| Final test run | `experiments/run_final.py --confirm-final` |
| Plots and report | `experiments/make_report.py` |

**Hardware:** on a free Colab T4, training used about 9.6 GB of GPU memory and ran at roughly 15 seconds per step for 2,769
steps, or about 12 hours. Training resumes from its last checkpoint.

## Evaluation safeguards

- The test split loads only when explicitly enabled, and each access is logged.
- Splits are checked against saved hashes.
- The final evaluation plan is hashed, and the script refuses to re-score the test set under a changed plan.
- Prompts and checkpoints are chosen on validation data only.
- Plots and reports are built from saved result files. Missing results are shown as pending.

## Project layout

```
src/          data, training, constrained decoding, beam search, evaluation
decoder/      from-scratch Qwen2 decoder and weight loader
experiments/  experiment scripts
configs/      YAML configs
notebooks/    Colab notebooks 01-08
app/          Gradio demo
tests/        pytest suite
results/      metrics, predictions, plots
docs/         data, evaluation protocol, technical report
```

## More detail

- [Evaluation protocol](docs/EVALUATION.md)
- [Technical report](docs/TECHNICAL_REPORT.md)
- [Project status](PROJECT_STATUS.md)

## License

Code is MIT licensed. MAVE labels are CC BY 4.0. Amazon review data has its own terms and is not redistributed here.
