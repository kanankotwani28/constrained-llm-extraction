"""Token-level analysis of free-form vs grammar-constrained decoding (same checkpoint, same prompts).

Key facts used for causal attribution:
  * Constrained greedy differs from free-form greedy ONLY at steps where the free-form argmax token is
    illegal under the grammar (argmax over a superset containing the argmax is the argmax).
    So every divergence is grammar-induced; what differs is *why* the free-form token was illegal.
  * Premature commitment (search error) test: take the free-form answer, re-serialise it in the
    grammar's canonical form, check it is grammar-legal, and compare its exact model log-probability
    with the constrained greedy output. If the correct answer is legal AND scores higher, greedy made a
    search error (it committed early to a locally likely, schema-legal, wrong token). If it scores lower,
    the constrained model genuinely prefers the wrong answer (a scoring/model error, not search).
  * Forced-prefix counterfactual: force the canonical correct answer's tokens up to and including the
    first token of the first wrong value, then let constrained greedy continue. Recovery means the
    error was caused by that early commitment.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict
from typing import Any

import torch

from src.beam_search import sequence_logprob
from src.constrained_decoder import GrammarCache, Tracer, generate_batch
from src.evaluation import evaluate_example, parse_output, schema_errors
from src.normalize import normalize_value
from src.prompts import serialize_target

TAXONOMY = [
    "premature_commitment",        # search error: correct legal answer has higher log-prob than greedy output
    "format_forced_divergence",    # free-form output schema-invalid (type/shape); forced change altered the value
    "attribute_ordering",          # free-form keys in a different order than the schema
    "length_limit",                # free-form had more values than maxItems, or constrained hit max tokens
    "tokenization",                # same text, different token path / non-canonical free-form tokens
    "eos_handling",                # free-form continued past the JSON (trailing text) or never closed
    "hallucinated_value",          # constrained value not present in the product text
    "model_preference",            # correct answer legal but scores LOWER than the wrong output
    "quantization",                # disagreement disappears with the FP16 (non-quantised) model
    "general_extraction_error",    # both free-form and constrained wrong
    "schema_error",                # gold answer not expressible under the schema
]


# --------------------------------------------------------------------------------- JSON position
def json_context(text: str) -> dict:
    """Where in the JSON object a text prefix ends: {'region': key|value|structure, 'key': ...}."""
    in_str = esc = False
    depth = 0
    cur_key, buf, last_str, expecting_key = None, "", None, False
    region = "structure"
    for ch in text:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
                last_str = buf
                region = "structure"
            else:
                buf += ch
            continue
        if ch == '"':
            in_str, buf = True, ""
            region = "key" if (depth == 1 and expecting_key) else "value"
        elif ch == "{":
            depth += 1
            expecting_key = True
        elif ch == ":":
            cur_key, expecting_key = last_str, False
        elif ch == "," and depth == 1:
            expecting_key = True
        elif ch == "[":
            depth += 1
        elif ch in "]}":
            depth -= 1
    return {"region": region if in_str else "structure", "key": cur_key, "in_string": in_str,
            "partial": buf if in_str else ""}


def first_divergence(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def canonical_answer(parsed: Any, example: dict) -> dict | None:
    """Free-form answer re-expressed in schema shape (only lossless coercions: str -> [str])."""
    if not isinstance(parsed, dict):
        return None
    out = {}
    for k in example["keys"]:
        v = parsed.get(k)
        if isinstance(v, str):
            v = [v]
        if v is not None and not (isinstance(v, list) and v and all(isinstance(x, str) for x in v)):
            return None
        out[k] = v
    return out


# --------------------------------------------------------------------------------- per case
def analyse_case(model, tok, grammar: GrammarCache, example: dict, prompt: list[int], ff_pred: dict,
                 cg_pred: dict, field_key: str, product_text: str, max_new_tokens: int) -> dict:
    """Trace both decodes, find the divergence, run the log-prob and forced-prefix counterfactuals."""
    tracer = Tracer(tok, top_k=10)
    ff = generate_batch(model, tok, [prompt], None, None, max_new_tokens, tracer=tracer)[0]
    ff_trace = tracer.traces[0]
    tracer = Tracer(tok, top_k=10)
    cg = generate_batch(model, tok, [prompt], [example["schema"]], grammar, max_new_tokens, tracer=tracer)[0]
    cg_trace = tracer.traces[0]
    div = first_divergence(ff["token_ids"], cg["token_ids"])
    res: dict[str, Any] = {"id": example["id"], "field": field_key, "divergence_step": div,
                           "freeform_output": ff["raw_output"], "constrained_output": cg["raw_output"],
                           "gold": example["gold_positive"].get(field_key), "reproduced": (
                               ff["raw_output"] == ff_pred["raw_output"] and cg["raw_output"] == cg_pred["raw_output"])}
    if div is not None and div < len(cg_trace):
        s = cg_trace[div]
        res["at_divergence"] = {
            "prefix": s.prefix, "json_context": json_context(s.prefix),
            "freeform_token": tok.decode([ff["token_ids"][div]]) if div < len(ff["token_ids"]) else None,
            "freeform_token_raw_prob": ff_trace[div].selected_raw_prob if div < len(ff_trace) else None,
            "constrained_token": s.selected_token, "constrained_token_raw_prob": s.selected_raw_prob,
            "constrained_token_masked_prob": s.selected_masked_prob, "legal_mass": s.legal_mass,
            "n_legal": s.n_legal, "top_raw": s.top_raw[:5], "top_legal": s.top_legal[:5],
            "grammar_jump_forward": s.jump_forward}
    parsed_ff, _ = parse_output(ff["raw_output"], "lenient")
    canon = canonical_answer(parsed_ff, example)
    res["freeform_schema_errors"] = schema_errors(parse_output(ff["raw_output"])[0], example["schema"]) \
        if parse_output(ff["raw_output"])[0] is not None else ["unparseable"]
    if canon is not None:
        canon_text = serialize_target(canon)
        canon_ids = tok.encode(canon_text, add_special_tokens=False) + [tok.convert_tokens_to_ids("<|im_end|>")]
        m = grammar.matcher(example["schema"])
        legal = all(m.accept_token(t) for t in canon_ids)
        res["canonical_freeform_answer"] = canon_text
        res["canonical_answer_legal"] = legal
        if legal:
            lp_canon = sequence_logprob(model, prompt, canon_ids)
            lp_cg = sequence_logprob(model, prompt, cg["token_ids"])
            res["logprob_canonical_correct"] = lp_canon
            res["logprob_constrained_greedy"] = lp_cg
            res["search_error"] = lp_canon > lp_cg
            # forced prefix: canonical answer up to the first token inside the wrong field's value
            marker = json.dumps(field_key, ensure_ascii=False) + ": "
            first_value_char = canon_text.find(marker) + len(marker) + 2  # skip '["'
            n_force = next(n for n in range(1, len(canon_ids) + 1)
                           if len(tok.decode(canon_ids[:n])) > first_value_char)
            forced = canon_ids[:n_force]
            cf = generate_batch(model, tok, [prompt], [example["schema"]], grammar, max_new_tokens,
                                forced_prefixes=[forced])[0]
            ev = evaluate_example(example, cf["raw_output"])
            fr = next(f for f in ev["fields"] if f["key"] == field_key)
            res["forced_prefix"] = {"n_forced_tokens": n_force, "forced_text": tok.decode(forced),
                                    "output": cf["raw_output"], "field_correct": fr["correct"]}
    res["ff_trace_logprob_sum"] = sum(torch.log(torch.tensor(max(t.selected_raw_prob, 1e-30))).item() for t in ff_trace)
    res["category"] = classify(res, example, product_text, field_key, ff_pred, cg_pred)
    return res


def classify(res: dict, example: dict, product_text: str, field_key: str, ff_pred: dict, cg_pred: dict) -> str:
    parsed_ff, err = parse_output(ff_pred["raw_output"], "strict")
    ctx = (res.get("at_divergence") or {}).get("json_context", {})
    if not cg_pred.get("finished", True):
        return "length_limit"
    if res.get("canonical_answer_legal") is False:
        return "schema_error"
    if isinstance(parsed_ff, dict):
        if list(parsed_ff) != list(example["keys"]) and set(parsed_ff) == set(example["keys"]) \
                and ctx.get("region") == "key":
            return "attribute_ordering"
        v = parsed_ff.get(field_key)
        cap = example["schema"]["properties"][field_key]["anyOf"][0]["maxItems"]
        if isinstance(v, list) and len(v) > cap:
            return "length_limit"
    if err is not None and parse_output(ff_pred["raw_output"], "lenient")[0] is None:
        lines = ff_pred["raw_output"].strip()
        return "eos_handling" if lines.startswith("{") else "format_forced_divergence"
    if res.get("search_error") and (res.get("forced_prefix") or {}).get("field_correct"):
        return "premature_commitment"
    if res.get("search_error") is False:
        return "model_preference"
    if res.get("freeform_schema_errors"):
        return "format_forced_divergence"
    cg_obj, _ = parse_output(cg_pred["raw_output"])
    vals = (cg_obj or {}).get(field_key) if isinstance(cg_obj, dict) else None
    if isinstance(vals, list) and any(normalize_value(x) not in normalize_value(product_text) for x in vals if isinstance(x, str)):
        return "hallucinated_value"
    return "tokenization"


def field_transitions(ev_a: list[dict], ev_b: list[dict]) -> Counter:
    a = {(r["id"], f["key"]): f["correct"] for r in ev_a for f in r["fields"]}
    b = {(r["id"], f["key"]): f["correct"] for r in ev_b for f in r["fields"]}
    c = Counter()
    for k in a:
        c[(a[k], b[k])] += 1
    return c


def summarise(cases: list[dict]) -> dict:
    cats = Counter(c["category"] for c in cases)
    se = [c for c in cases if "search_error" in c]
    return {"n_cases": len(cases), "taxonomy": {k: cats.get(k, 0) for k in TAXONOMY},
            "search_error_rate_among_testable": (sum(c["search_error"] for c in se) / len(se)) if se else None,
            "forced_prefix_recovery_rate": (sum(c["forced_prefix"]["field_correct"] for c in cases if "forced_prefix" in c)
                                            / max(1, sum("forced_prefix" in c for c in cases))),
            "reproduction_rate": sum(c["reproduced"] for c in cases) / max(1, len(cases))}


def trace_to_json(t) -> dict:
    return asdict(t)
