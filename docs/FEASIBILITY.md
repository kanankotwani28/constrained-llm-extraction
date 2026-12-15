# Phase 1 — Technical Feasibility Analysis

Date: 2026-12-14. Every fact below is marked **[verified]** (checked against the source, or executed here)
or **[estimate]** (reasoned, not yet measured). No experimental result exists yet.

## 1. MAVE dataset

**[verified]** from the official README, file tree and label samples
(`google-research-datasets/MAVE@main`):

| Fact | Detail |
|---|---|
| Released content | **Labels only**: `labels/mave_positives_labels.jsonl` (744,855,753 bytes, Git LFS) and `labels/mave_negatives_labels.jsonl` |
| Label record | `{"id": ASIN, "category": str, "attributes": [{"key": str, "evidences": [{"value", "pid", "begin", "end"}]}]}` |
| Negatives | Same format with `"evidences": []`: the (product, attribute) pair is confirmed absent |
| Product text | Not included. Obtained by joining ASINs with `All_Amazon_Meta.json` from **Amazon Review Data (2018)** and running MAVE's Apache Beam cleaner (`clean_amazon_product_metadata_main.py`). The span offsets `pid/begin/end` are only valid against that cleaned text |
| Paragraph sources | `title`, `description`, `feature`, `brand` (constants in the cleaning script) |
| Scale | 2,226,509 positive products / 2,987,151 pairs; 1,248,009 negative products; 1,257 categories; 705 attributes |
| Shape | 94% of positive products have 1–2 attributes; `Type` dominates. The sample averages 3.7 evidences per attribute, often different surface forms (e.g. `baking mat`, `oven`) |
| **Official split** | **None.** README and repo define no train/test split |

**Blocker (needs you):** the Amazon 2018 metadata is behind a Google Form
(<https://nijianmo.github.io/amazon/index.html> → forms.gle). The public UCSD mirror paths return 404.
`McAuley-Lab/Amazon-Reviews-2023` on HF is public, but its text differs from the 2018 snapshot, so
MAVE's character offsets would not align. Using it would mean re-locating evidence spans by string
match, which is a weaker, non-canonical reconstruction. **Recommendation: request 2018 access.**
The 2023 fallback is only worth it if access is refused, and would be documented as a deviation.

**Split methodology (decision):** with no official split, I use a seeded (42) **grouped** split.
Products are first clustered by exact-text hash plus MinHash near-duplicate detection
(Jaccard ≥ 0.85 on 5-gram shingles of the title), and whole clusters are assigned to
train/val/test, so near-duplicates never cross splits. Category stratification keeps the test
distribution representative. Sizes: 30,000 / 3,000 / 5,000 drawn from ~2.2M candidates, so there
is ample supply.

## 2. Qwen2.5-1.5B architecture

**[verified]** `config.json` from the Hub, and the module structure from transformers 5.27.1 on the meta device:

| Field | Value | Consequence |
|---|---|---|
| hidden / intermediate | 1536 / 8960 | MLP holds 76% of LoRA capacity per rank |
| layers | 28 | |
| heads / KV heads / head_dim | 12 / 2 / 128 | GQA group size 6; k/v proj out = 256 |
| vocab_size (config) | 151,936 | tokenizer has 151,665, so **logit width ≠ tokenizer size** and the 271 padding ids must be masked |
| rope_theta | 1,000,000 | standard (non-scaled) RoPE |
| rms_norm_eps | 1e-6 | |
| tie_word_embeddings | true | lm_head shares embed weight |
| biases | q/k/v **have** bias; o and MLP do not | |
| total params | **1,543,714,304** (closed form == PEFT on full-shape meta model) | |
| EOS | `<|im_end|>` (151645); `<|endoftext|>` (151643) is pad | XGrammar's default stop set is `[151645]` only |

## 3. Exact LoRA parameter counts

LoRA on W ∈ ℝ^{out×in} adds A ∈ ℝ^{r×in}, B ∈ ℝ^{out×r} ⇒ **r·(in+out)** parameters.

Per layer at r = 1: q 3,072 · k 1,792 · v 1,792 · o 3,072 → **attention 9,728**;
gate 10,496 · up 10,496 · down 10,496 → **MLP 31,488**. Multiply by 28 layers and by r.
Percentages use PEFT's denominator (base + adapter).

**[verified]** by `python -m src.lora_math`, and matched exactly by `peft.get_peft_model` on the
full-size architecture (tests/test_lora_math.py, scripts/validate_env.py):

| Modules | r=8 | r=16 | r=32 |
|---|---|---|---|
| attention only (q,k,v,o) | 2,179,072 (0.141%) | 4,358,144 (0.281%) | 8,716,288 (0.561%) |
| attention + all MLP (7 modules) | 9,232,384 (0.595%) | **18,464,768 (1.182%)** | 36,929,536 (2.336%) |
| attention + gate + up | 6,881,280 (0.444%) | **13,762,560 (0.884%)** | 27,525,120 (1.752%) |
| attention + up + down | 6,881,280 (0.444%) | 13,762,560 (0.884%) | 27,525,120 (1.752%) |
| attention + down | 4,530,176 (0.293%) | 9,060,352 (0.584%) | 18,120,704 (1.160%) |

**Conclusion:** "attention+MLP at r16 with 0.9%" is **not** the all-7-module config (that is 1.18%).
The closest honest configuration is **attention + gate_proj + up_proj (or + up_proj + down_proj)
at r=16 = 0.884%**, which rounds to 0.9%. I will run both the full 7-module config and the selective
one, and report whichever the measurements favour, with its exact percentage.

Caveat for the GPU check: PEFT reports `Params4bit` as `numel×2` to undo 4-bit packing.
`validate_env.py --gpu` asserts that the count on the *quantized* model equals the closed form.

## 4. XGrammar integration

**[verified, executed]** with xgrammar 0.2.9 and the real Qwen tokenizer:

- `TokenizerInfo.from_huggingface(tok, vocab_size=151936)` → `BYTE_LEVEL`, padded to logit width.
- `GrammarCompiler(info).compile_json_schema(schema, any_whitespace=False, strict_mode=True)`;
  the compiler has a built-in cache, and I add a per-category dict cache on top.
- `allocate_token_bitmask` → `fill_next_token_bitmask(bitmask, i)` per row →
  `apply_token_bitmask_inplace(logits, bitmask)` sets illegal logits to −inf (CPU path works;
  CUDA/Triton on Colab) → `accept_token`. After the closing `}` the only legal token is `<|im_end|>`;
  `is_terminated()` is true after accepting it.
- **`GrammarMatcher.fork()` exists** and deep-copies parse state, so beam search can clone
  per-beam grammar state directly. I verified fork independence. `rollback(n)` is also available,
  for forced-prefix counterfactuals.
- **Formatting gotcha:** with `any_whitespace=False` the grammar accepts only `", "` / `": "`
  separators (Python `json.dumps` default) and rejects compact `{"a":1}`. SFT targets **must** be
  serialised with `json.dumps(obj, ensure_ascii=False)` default separators. Otherwise the grammar
  forces token sequences the fine-tuned model never saw, which is a confound for Phase 7.
- **Property order:** `any_order=False` (default) enforces schema order, so SFT targets must list keys in
  schema order. This is another controlled confound.
- **100% validity is not automatic:** if `max_new_tokens` runs out mid-object, the output is
  invalid even under constraint. I'll bound output length via `maxItems`/`maxLength` in the schema so that
  `max_new_tokens` provably covers the longest legal completion, and I'll keep truncations in the
  denominator if they happen.

## 5. Target-by-target assessment

| Target | Assessment |
|---|---|
| Base free-form validity **82%** | **Uncertain.** Outputs are tiny (1–2 attributes), and Qwen2.5-1.5B-Instruct usually emits parseable JSON; failures will mostly be markdown fences, prose, and wrong key names or types. The number depends heavily on the **pre-registered parse rule**. Decision: *strict* (whole output must be one JSON value; no fence stripping) is primary, and *lenient* (strip a single surrounding fence only) is secondary; both are reported. I will not degrade the prompt to reach 82%. Measured on validation first. |
| Base constrained validity **100%** | **Feasible** given the length bound above. |
| 68% → 84% field accuracy | **Plausible but metric-dependent.** Multiple valid values per attribute (any-evidence match after normalisation) and confirmed-null negatives make the metric well-defined. Fine-tuning gains of this size are typical for span-style extraction. |
| attn+MLP beats attention-only by **3.2 pts** at r16, **0.9%** params | Percentage: only the selective config (0.884%). The gap must be measured. With 4.4M vs 13.8M parameters a positive gap is likely, but its size is unknown. |
| Constrained greedy **drops 2.4 pts** | **Likely not reproducible as stated.** A fine-tuned model already emits schema-valid JSON almost always, so the mask rarely changes a token, and converting invalid→valid outputs tends to *raise* accuracy. A real drop needs the grammar to override tokens on otherwise-valid outputs: separator/token-boundary mismatch, property order, enum value sets, or length caps. I'll control the first two (they are bugs, not findings) and decide enum-vs-free-string schemas on validation before test. If the measured drop is ≈0, I'll report that, and the beam-search "recovery" claim falls with it. |
| Beam-4 **recovers 1.6 pts** | Conditional on the above. Beam search itself and its recovery unit test are feasible either way. |
| Decoder from scratch, **≤1e-4** max-abs logit diff | **Feasible.** In FP32 with identical weights, the remaining differences come from op ordering (SDPA vs explicit softmax, RoPE cos/sin precompute): expected ~1e-5 on logits of magnitude ~20–30. Run on T4 in FP32 (T4 has no TF32) with the custom model **sharing** HF's weight tensors, so peak memory is ~6.2 GB instead of 12.4 GB. ~400 lines is realistic. |

## 6. Compute plan (T4 16 GB, fp16 compute, no bf16) — [estimate]

Assumptions: ~600 tokens per example (prompt ~450 + target ~40 + template). QLoRA throughput on
T4 with gradient checkpointing is ~1.0–1.5k tokens/s.

| Phase | GPU-hours | Peak VRAM | Storage |
|---|---|---|---|
| 2 Data (CPU; Beam cleaning of ~12 GB meta, or a streaming ASIN filter) | 0 (2–4 CPU-h) | – | ~15 GB raw, <300 MB processed |
| 3 Baseline free-form: val 3k + test 5k | ~1–1.5 | ~4 GB | <100 MB preds |
| 4 Constrained greedy: val + test | ~1.5–2 | ~4 GB | |
| 5 One full QLoRA run (30k × 3 epochs ≈ 54M tokens) | **~10–15** | ~9–11 GB (mb 4, seq 1024) | adapter ~55 MB / ckpt ~170 MB |
| 6 Ablation, full factorial (18 configs × full training) — not planned | **~200** | as above | ~2 GB checkpoints |
| 6 Ablation as planned: 7 screens (~7 h) + 3 matched-budget 1-epoch full-data runs (~14 h); the winner gets the Phase-5 3-epoch run | **~21** | ~9–11 GB | ~2 GB checkpoints |
| 7 Error analysis (traces, forced prefixes, val) | ~2–3 | ~5 GB | ~1 GB traces |
| 8 Beam widths 1/2/4/8 on val + beam-4 on test | ~6–8 | ~6–8 GB at width 8 | |
| 9–10 Decoder parity (FP32) | ~0.5 | ~7 GB | |
| **Total (as planned)** | **~45–55 GPU-h** (+~9 h for extra seeds) | | ~25 GB on Drive |

**Colab Free struggles with ~50 GPU-hours** (session caps and fluctuating daily quotas).
Compute-efficient options that keep comparisons valid:

1. **One-factor-at-a-time screening: 7 arms** (configs/ablation.yaml), 6k examples × 1 epoch (~45–60 min each): rank ∈ {8,16,32} at α/r=2 with attn+gate+up;
   α ∈ {16,32,64} at r=16; module set ∈ {attn, attn+gate+up, all-7} at r=16, α=32. Every arm
   uses the same subset, steps, seed and evaluation. That is ~6–7 h.
2. **Stage 2 at matched budget:** full 30k data but 1 epoch for the 3 finalists (~4–5 h each), then
   3 epochs only for the winner. Report that the module comparison was made at a 1-epoch budget.
3. Use **packing-free completion-only loss with length-grouped batching** to cut padding waste by ~30%.
4. Use Kaggle (free, 2×T4, ~30 GPU-h/week) alongside Colab. The code is platform-agnostic; checkpoints go to Drive or Kaggle datasets.

The full factorial alternative would be ~200 GPU-hours, so (1)–(3) are what makes the study fit.

## 7. Decisions recorded

1. Grouped near-duplicate-aware seeded split (no official split exists).
2. Strict parse rule is primary for validity; lenient is reported alongside.
3. SFT targets use `json.dumps` default separators and schema key order, to match the grammar.
4. "0.9% attention+MLP" is implemented as attention + gate + up at r16 (0.884%); all-7 (1.182%) is reported too.
5. Decoder parity runs in FP32 on GPU with shared weight storage.
6. Dependencies are pinned to versions installed together and verified here (see requirements.txt).
