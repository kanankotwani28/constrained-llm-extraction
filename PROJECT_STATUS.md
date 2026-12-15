# Project Status

Last updated: 2026-12-14

Legend: ✅ executed and passing · 🔍 written and inspected, not executed end to end · ⏳ pending (needs GPU and/or data) · ⛔ blocked

## Phase overview

| # | Phase | Code | Executed |
|---|---|---|---|
| 1 | Feasibility + environment | ✅ | ✅ CPU; `validate_env.py --gpu --train-step` 🔍 (needs a T4) |
| 2 | Data pipeline, schemas, splits, EDA | ✅ | ✅ on synthetic fixtures · ✅ 2023 alignment on one real category (Musical Instruments) · ⏳ full build (Colab) |
| 3 | Baseline + evaluation framework | ✅ | ✅ evaluation unit tests; ✅ pipeline smoke test (tiny random model) · ⏳ real baseline |
| 4 | XGrammar constrained decoding | ✅ | ✅ toy LM + tiny Qwen2 + real tokenizer · ⏳ 1.5B on MAVE |
| 5 | QLoRA fine-tuning | ✅ | ✅ 2 steps + resume on a tiny model (CPU, no 4-bit) · ⏳ T4 |
| 6 | Ablation | ✅ | ⏳ T4 |
| 7 | Error analysis | ✅ | ✅ detects and recovers a planted premature-commitment case · ⏳ real model |
| 8 | Constrained beam search | ✅ | ✅ toy LM (greedy trap) + tiny Qwen2 (exact log-prob) · ⏳ real model |
| 9 | From-scratch decoder | ✅ 377 lines | ✅ tiny-config parity, RoPE/GQA/cache/LoRA-merge tests |
| 10 | Numerical parity, real 1.5B weights | ✅ | ✅ base model, FP32 on CPU (see below) · ⏳ fine-tuned |
| 11 | Final benchmark, plots, report | ✅ | ✅ plots/report on synthetic-format files (tests) · ⏳ real |
| 12 | Docs, demo, notebooks | ✅ | ✅ Gradio UI builds (`--check`); notebooks generated · 🔍 not run on Colab |

## Measured results

Only the following measurements exist. All other numbers in this repo are targets (results/targets.json).

- **LoRA parameter counts** (closed form == PEFT on the full-shape model): attention-only r16 = 4,358,144 (0.281%);
  attention + gate + up r16 = 13,762,560 (0.884%); all 7 modules r16 = 18,464,768 (1.182%).
- **Decoder parity, real Qwen2.5-1.5B-Instruct, FP32, CPU**: (`results/metrics/decoder_parity_base.json`)
  - vs HF **eager** attention: max |logit diff| **0.0** (bit-identical) at sequence lengths 31 / 56 / 342 / 618
  - vs HF **SDPA** attention: max **9.97e-5**, mean ≤ 7.2e-6. This meets the 1e-4 target, but only narrowly; the gap comes from SDPA's fused op order
  - argmax agreement 100% in all 8 cases; KV-cached greedy generation **token-identical** to HF `generate` in 4/4 prompts
  - our cached vs uncached logits: max 1.0e-4 (different matmul shapes; argmax unchanged)
  - The fine-tuned (merged-LoRA) parity run waits on a trained adapter. Merged-LoRA parity is tested on a tiny model.

## Data source decision (2026-12-15)

The default text source is the **public Amazon Reviews 2023** metadata, with MAVE evidence re-located (`src/align2023.py`,
docs/DATA_2023.md). Results are named "MAVE labels re-aligned to Amazon Reviews 2023", not canonical MAVE. Measured:
- 45.5% of 238,740 MAVE ids exist in 2023;
- on real Musical Instruments data, 95.6% of found positive products kept every attribute, 92.4% of values were located,
  and there were **0** offset mismatches after the merge step;
- 98.4% of negative products were kept.

The canonical 2018 path is still available (`source: amazon2018`).

## Findings during implementation

1. **XGrammar 0.2.9: `maxLength`/`pattern` on strings rejects every JSON escape** (`\"`, `\\`). Schemas
   therefore bound list length (`maxItems`) but not string length. Pinned by `tests/test_schema.py::test_string_length_keywords_break_escapes`.
2. **transformers 5.x API changes**, handled in code: `past_key_values` → `cache`; `warmup_ratio` removed (float `warmup_steps`);
   `group_by_length` → `train_sampling_strategy`; `gradient_checkpointing` → `activation_checkpointing`.
3. **Logit width (151,936) ≠ tokenizer size (151,665).** XGrammar needs `vocab_size=151936` so the bitmask covers the padding rows.
4. **With `any_whitespace=False`**, XGrammar accepts only `", "` / `": "` separators in schema key order. SFT targets are
   serialised in exactly that form, so fine-tuning and constraints agree.
5. **Qwen's shipped `generation_config.json` sets `repetition_penalty=1.1`** (plus sampling params). HF `generate`
   applies the repetition penalty even with `do_sample=False`, so a "greedy" HF reference is not greedy. The first parity run
   showed 25–53% token agreement for exactly this reason. The fix is an explicit `GenerationConfig(repetition_penalty=1.0)`.
   Experiment inference is unaffected: it uses its own decode loop, never `hf.generate`.
6. MAVE's Beam cleaner writes unsharded output (`shard_name_template=''`), verified from its source.

## Test suite

`python -m pytest` (CPU, Windows, Python 3.13.5): **107 passed** in 74 s (5 warnings: pin_memory without accelerator, library deprecations). GPU-marked tests are not run locally.

## What the user must do next

1. Run `notebooks/01_data_preparation.ipynb` (CPU runtime). It streams the public Amazon Reviews 2023 metadata, so no
   access form is needed. It probably touches most of the ~120 GB of category files, but keeps only matching rows.
2. Then run 02 → 08 on a T4. Compute estimate is ~45–55 T4 GPU-hours:
   baseline ~2 h, QLoRA ~12 h, ablation ~20–30 h, beam and analysis ~9 h, final ~8 h. Colab Free alone is marginal; Kaggle's
   free T4 quota is a usable supplement.
3. Freeze the prompt version and checkpoints (validation only), then run notebook 08 **once**.

## Experimental decisions

1. MAVE has no official split, so it is a seeded (42), near-duplicate-grouped split of exactly 30,000 / 3,000 / 5,000 products.
2. Task = attribute-query extraction. Requested keys = annotated (positive + confirmed-negative) attributes of the product.
3. Validity uses the strict parse rule as primary and lenient (fence strip) as secondary, pre-registered in docs/EVALUATION.md.
4. "0.9% attention + MLP" = attention + gate_proj + up_proj at r16 (0.884%). All seven modules is 1.182%.
5. Ablation: a 7-arm one-factor-at-a-time screen, then 3 matched-budget full-data runs, then extra seeds for the module comparison.
6. Decoder parity in FP32 with shared weight storage, against eager and SDPA attention.

## Risks

- Data: re-aligned 2023 text is not canonical MAVE. Negative-only products cannot be checked for reused ASINs, and the
  category mix differs (clothing coverage 16–35%). Yield (~96k positive products at rate 0.10) is extrapolated
  from one category; the real build reports the actual number.

- The 2.4-point constrained-greedy drop and 1.6-point beam recovery may not reproduce once formatting confounds are
  controlled. They will be reported as measured, whatever the sign.
- Base free-form validity depends on the parse rule. It will not be tuned toward the 82% target.
- Colab's preinstalled torch/CUDA may differ from the CPU pins. `validate_env.py --gpu` is the gate.
- bitsandbytes 4-bit and paged optimizers have not been executed (no GPU locally). The training path was tested without quantisation.
