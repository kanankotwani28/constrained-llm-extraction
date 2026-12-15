# Interview preparation notes

Short answers first, then the reasoning. Numbers marked *(measured)* must be copied from
`results/RESULTS.md` after the experiments run. Never quote the targets as results.

## Grammar-constrained decoding

**Q: How does XGrammar guarantee valid JSON?**
The JSON schema compiles to a context-free grammar, run as a pushdown automaton. At each step the matcher
yields a bitmask over the whole vocabulary (one bit per token, packed into int32 words). Illegal logits are set to −∞ *before*
argmax or softmax, so an illegal token has probability exactly 0. The chosen token advances the automaton. XGrammar is fast
because it splits tokens into context-independent ones (legality precomputed per automaton position) and a small
context-dependent set checked at runtime, and caches the results.

**Q: Why mask with −∞ rather than subtracting a large number?** −∞ gives an exact zero after softmax regardless of
logit scale. A finite penalty can still lose to a huge logit, and it distorts renormalisation.

**Q: Can constrained decoding still produce invalid output?** Yes, if generation stops on the length budget before
the grammar completes. We count those as invalid. We also *removed* `maxLength`, because in XGrammar 0.2.9 it made JSON
escapes illegal (a real, tested finding).

**Q: Why might constraints *hurt* accuracy?** Greedy picks the best *legal* token now. If the model's preferred
continuation is illegal (wrong shape, wrong key order, a non-canonical separator), the mask forces an
alternative, and later tokens are conditioned on a prefix the model never intended (exposure to an off-distribution
prefix). Greedy can also commit early to a high-probability legal prefix whose completions are all worse:
the classic search error that beam search addresses.

**Q: How did you show causation, not correlation?** Two counterfactuals per regressed field. (1) Exact log-prob:
is the correct answer, re-expressed legally, *more* likely than what greedy produced? If so, it's a search error.
(2) Forced prefix: force the correct answer's first value token and let greedy continue. Recovery pins the error to that
commitment. Beam improving accuracy alone would not prove it.

## Beam search details

- Per-beam grammar state: `GrammarMatcher.fork()` deep-copies the parse state. We fork for all but the last child of a
  parent, so we never copy more than needed and never mutate a state another child still needs.
- KV cache: after selecting parents, `cache.reorder_cache(parent_idx)` permutes batch rows. A test checks that the
  reported beam score equals the exact sequence log-probability, which is only true if reordering is correct.
- Length normalisation: score / len^λ. λ = 0 favours short outputs, λ = 1 is the per-token average.
- Determinism: sort candidates by (−score, flat index). Only a stop token ranked within the top W closes a hypothesis.

## QLoRA

- **LoRA**: ΔW = (α/r)·B·A. B starts at 0, so training starts exactly at the base model. Parameters = r(in+out) per layer.
- **NF4**: 4-bit codes at quantiles of N(0,1), which is information-theoretically good for normally distributed weights, with block-wise absmax
  scaling over blocks of 64. **Double quantisation** quantises those scales too (~0.37 bits/param saved).
- **Paged AdamW 8-bit**: optimizer states quantised to 8 bits and paged to CPU on memory spikes.
- **Gradient checkpointing**: recompute activations in the backward pass, trading about 30% compute for memory.
- **FP16 on T4**: Turing has no BF16. Loss scaling handles FP16's narrow exponent range.
- **Why attention + MLP > attention-only?** In this model the MLP holds about 76% of each layer's
  weights (3 × 1536 × 8960 vs q/k/v/o), and MLPs are thought to store much of the factual and lexical mapping. Adapting them
  adds capacity where extraction-specific mappings live. Whether it wins here: *(measured)*.
- **Why 0.9% and not 1.18%?** All seven modules at r16 = 18.46M = 1.182%. Attention + gate + up = 13.76M = 0.884%.
  I derived it in closed form and asserted equality with PEFT at runtime.

## Decoder from scratch

- **RMSNorm**: x / sqrt(mean(x²) + ε) · w, with no mean subtraction and no bias. Statistics in fp32.
- **RoPE**: rotates dimension pairs (i, i + d/2) by angle p·θ^(−2i/d). q·k then depends only on the relative position (tested).
  θ = 10⁶ for Qwen2.5, which suits long context.
- **GQA**: 12 query heads share 2 KV heads, so the KV cache is 6× smaller. Implemented as `repeat_interleave` on the head
  dimension.
- **Qwen specifics**: q/k/v have biases and o_proj does not. The embedding is tied to the LM head. The logit width is 151,936,
  while the tokenizer has 151,665 entries.
- **Parity at 1e-4**: same FP32 weights (shared storage, not copies), the same mask construction, the same fp32 softmax. Differences come only
  from op order (fused SDPA vs explicit softmax) and are ~1e-5 or less. Comparing against a 4-bit model would measure
  quantisation, not implementation bugs.
- **A pitfall I hit**: logits were bit-identical, yet greedy generations disagreed. The cause was the checkpoint's
  `generation_config.json` (repetition_penalty 1.1), which HF applies even with `do_sample=False`. Lesson: compare against an
  explicit `GenerationConfig`, and don't attribute a mismatch to your own code until the reference is pinned down.
- **KV cache**: store post-RoPE keys, and append per step. Positions must count *real* tokens under left padding
  (cumsum of the mask), otherwise padded rows get shifted positions.

## Data: re-aligning MAVE to public text

**Q: MAVE has no text. Where does yours come from?** The original 2018 metadata is gated, so I rebuilt the text from the
public Amazon Reviews 2023 metadata. I joined on `parent_asin`, mirrored MAVE's cleaning rules, and re-located each evidence
value on word boundaries. I measured before committing: 45.5% id overlap, and on one full category 95.6% of products kept
every attribute with zero offset errors. Products with any unlocatable attribute are dropped. That also catches reused
ASINs; one id labelled as a 4/4 violin is now a USB hub. I name the data "MAVE labels re-aligned to 2023 text" and
never compare it directly with the MAVE paper.

**Q: Why not filter by category too?** I measured it: only 44% exact matches, and the misses were taxonomy renames, not wrong
products. A filter that removes more good data than bad is worse than none.

## Evaluation and integrity

- Validity uses the full denominator (5,000), with no repair of outputs before measuring. Lenient (fence-stripped) validity is reported separately.
- The field metric handles multiple valid surface forms (any MAVE evidence), confirmed-absent attributes (gold null) and
  unannotated attributes (never asked).
- Paired bootstrap at product level, because fields within one product are correlated.
- Test-set guard: an env-var lock, an access log, manifest hashes, and a frozen-plan hash that blocks re-tuning on test.
- Near-duplicate-aware split: Amazon has many variant listings (sizes, colours). Without grouping, test accuracy is
  inflated by memorised near-copies.
