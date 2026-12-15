# Evaluation protocol (pre-registered)

Implemented in `src/evaluation.py`, tested in `tests/test_evaluation.py`. Identical rules for every
experiment. Fixed on 2026-12-14, before any model output was produced.

## Units

- **Example**: one product listing. A request asks for a set of attribute names: every annotated
  attribute of that product, positive or confirmed-negative.
- **Field**: one requested (product, attribute) pair. Gold is either
  - **positive**: the set of all MAVE evidence values for that attribute (several valid surface forms), or
  - **negative**: MAVE confirms the attribute is absent, so gold = `null`.
- **Unannotated attributes** are never requested, so they are never scored. Extra keys the model invents
  are ignored for field scoring but make the output schema-invalid.

## Validity (denominator = every example, e.g. all 5,000 test listings)

| metric | definition |
|---|---|
| parse validity (strict, **primary**) | the entire raw output (surrounding whitespace allowed) is one JSON value. No repair: no fence stripping, trailing-text removal, or quote fixing |
| schema validity (strict, **primary**) | parse-valid AND zero errors from `jsonschema` Draft 2020-12 against the example's schema |
| lenient variants | the same, after stripping one surrounding markdown code fence. Reported alongside, never instead |

Failed generations, truncations (`max_new_tokens` reached before EOS) and malformed outputs all stay in
the denominator. A constrained output that never terminated counts as invalid.

## Field correctness

| case | correct iff |
|---|---|
| positive field, **primary (normalised)** | prediction is a non-empty list of strings and **every** predicted value matches some gold value after normalisation |
| positive field, strict variant | as above with exact string match (only outer whitespace trimmed) |
| positive field, "any" variant | at least one predicted value matches |
| negative field | prediction is `null` |
| key missing, wrong type (e.g. a bare string), unparseable output | incorrect |

Normalisation (`src/normalize.py`, shared with preprocessing): NFKC → typographic quotes/dashes to
ASCII → casefold → collapse whitespace → strip edge punctuation `.,;:!?()[]{}'"-`.

**Field-level accuracy** = correct fields / all requested fields (positives + negatives).

## Derived metrics

- **Micro P/R/F1** (MAVE-style). TP = positive field correctly extracted. FP = values predicted for a
  negative field, or wrong values on a positive field. FN = positive field not correctly extracted
  (null, missing, wrong, or unparseable).
- **Macro F1** = mean of per-attribute F1 over attributes that have at least one positive field.
- **Product exact match**: every field of the product is correct.
- **Hallucinated attribute rate** = negative fields predicted non-null / negative fields.
- **Missing attribute rate** = positive fields predicted null or missing / positive fields.
- **Per-category and per-attribute accuracy**, with counts.
- **Latency** = batch wall time / batch size (amortised per listing; mean, p50, p90, p99), measured
  with `cuda.synchronize`. **Tokens/s** = generated tokens / summed latency. **Peak GPU memory** comes from
  `torch.cuda.max_memory_allocated`.

## Statistics

- Validity: Wilson 95% interval.
- Accuracy: product-level (cluster) bootstrap, 2,000 resamples, 95% percentile interval.
- Comparisons between two systems on the same examples: paired product-level bootstrap of the
  difference (10,000 resamples), giving the 95% CI and a two-sided bootstrap p-value.

## Data hygiene

- Test split loads only with `SCE_FINAL_EVAL=1`; every access is logged to `data/manifests/test_access_log.jsonl`.
- Every split file is checked against its immutable manifest hash on load.
- Prompt version, checkpoints, beam width and every decoding setting are chosen on validation. `experiments/run_final.py`
  records a hash of the frozen plan and refuses to re-evaluate a run name under a different plan.
- Examples whose gold evidence falls outside the truncated input are **kept and flagged** in evaluation
  (`evidence_truncated_examples` in every metrics file) and dropped only from training.
