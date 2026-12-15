"""Batched greedy decoding with optional token-level XGrammar constraints.

Free-form and constrained modes share this single loop (same model call, same batching, same stop
rule, same max_new_tokens), so the only difference between them is the logit mask:

    logits_t = model(prefix)                      # [B, V]   V = config.vocab_size (151936)
    fill_next_token_bitmask(matcher_b) for b      # legal tokens under the grammar state
    apply_token_bitmask_inplace(logits_t, mask)   # illegal -> -inf  (constrained mode only)
    y_t = argmax(logits_t)  (or a forced token)   # greedy selection
    matcher_b.accept_token(y_t)                   # advance the grammar state

Each batch row owns an independent GrammarMatcher. Compiled grammars are cached by schema.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import xgrammar as xgr

STOP_TOKENS = ("<|im_end|>", "<|endoftext|>")


# ------------------------------------------------------------------------------------ grammar
class GrammarCache:
    """TokenizerInfo + compiler built once; compiled grammars memoised per canonical schema string."""

    def __init__(self, tokenizer, vocab_size: int, any_whitespace: bool = False, strict_mode: bool = True):
        self.stop_ids = [tokenizer.convert_tokens_to_ids(t) for t in STOP_TOKENS]
        self.info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=vocab_size,
                                                       stop_token_ids=self.stop_ids)
        self.compiler = xgr.GrammarCompiler(self.info)
        self.vocab_size = vocab_size
        self.any_whitespace = any_whitespace
        self.strict_mode = strict_mode
        self._cache: dict[str, Any] = {}
        self.hits = self.misses = 0

    def compiled(self, schema: dict):
        key = json.dumps(schema, sort_keys=False, ensure_ascii=False)
        g = self._cache.get(key)
        if g is None:
            self.misses += 1
            g = self.compiler.compile_json_schema(key, any_whitespace=self.any_whitespace,
                                                  strict_mode=self.strict_mode)
            self._cache[key] = g
        else:
            self.hits += 1
        return g

    def matcher(self, schema: dict) -> xgr.GrammarMatcher:
        return xgr.GrammarMatcher(self.compiled(schema))


# ------------------------------------------------------------------------------------ model helpers
def left_pad(batch_ids: list[list[int]], pad_id: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    n = max(len(x) for x in batch_ids)
    ids = torch.full((len(batch_ids), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch_ids), n), dtype=torch.long)
    for i, x in enumerate(batch_ids):
        ids[i, n - len(x):] = torch.tensor(x)
        mask[i, n - len(x):] = 1
    return ids.to(device), mask.to(device)


@torch.no_grad()
def prefill(model, ids: torch.Tensor, mask: torch.Tensor):
    """Run the prompt; returns (last-position logits [B, V] fp32, cache, next position ids [B, 1])."""
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    out = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True, logits_to_keep=1)
    return out.logits[:, -1, :].float(), out.cache, pos[:, -1:] + 1


@torch.no_grad()
def decode_step(model, tokens: torch.Tensor, mask: torch.Tensor, pos: torch.Tensor, cache):
    out = model(input_ids=tokens, attention_mask=mask, position_ids=pos, cache=cache, use_cache=True)
    return out.logits[:, -1, :].float(), out.cache


def legal_mask(matchers: list, rows: list[int], vocab: int, device) -> torch.Tensor:
    """Packed int32 bitmask [B, ceil(V/32)] with the legal tokens of each listed row."""
    bm = xgr.allocate_token_bitmask(len(matchers), vocab)
    for r in rows:
        matchers[r].fill_next_token_bitmask(bm, r)
    return bm.to(device)


# ------------------------------------------------------------------------------------ tracing
@dataclass
class StepTrace:
    step: int
    prefix: str
    top_raw: list[tuple[str, int, float, float]]      # (token, id, logit, prob) before masking
    top_legal: list[tuple[str, int, float, float]]    # after masking: (token, id, logit, renormalised prob)
    n_legal: int
    legal_mass: float                                 # raw probability mass on legal tokens
    selected: int
    selected_token: str
    selected_raw_prob: float
    selected_masked_prob: float
    raw_argmax_legal: bool
    forced: bool
    jump_forward: str                                 # grammar-state summary: deterministic continuation


@dataclass
class Tracer:
    tokenizer: Any
    top_k: int = 10
    rows: set[int] | None = None
    traces: dict[int, list[StepTrace]] = field(default_factory=dict)

    def record(self, step, row, raw_logits, masked_logits, selected, prefix_ids, matcher, forced):
        if self.rows is not None and row not in self.rows:
            return
        tok = self.tokenizer
        raw_lp = torch.log_softmax(raw_logits, -1)
        k = self.top_k
        top_raw = [(tok.decode([i]), int(i), float(raw_logits[i]), float(raw_lp[i].exp()))
                   for i in raw_logits.topk(k).indices.tolist()]
        if masked_logits is not None:
            legal = torch.isfinite(masked_logits)
            m_lp = torch.log_softmax(masked_logits, -1)
            top_legal = [(tok.decode([i]), int(i), float(masked_logits[i]), float(m_lp[i].exp()))
                         for i in masked_logits.topk(min(k, int(legal.sum()))).indices.tolist()]
            n_legal, legal_mass = int(legal.sum()), float(raw_lp[legal].exp().sum())
            sel_masked = float(m_lp[selected].exp())
            jf = matcher.find_jump_forward_string() if matcher is not None else ""
        else:
            top_legal, n_legal, legal_mass, sel_masked, jf = [], raw_logits.numel(), 1.0, float(raw_lp[selected].exp()), ""
        self.traces.setdefault(row, []).append(StepTrace(
            step, tok.decode(prefix_ids), top_raw, top_legal, n_legal, legal_mass, int(selected),
            tok.decode([selected]), float(raw_lp[selected].exp()), sel_masked,
            bool(int(raw_logits.argmax()) == int(selected)) if masked_logits is None
            else bool(torch.isfinite(masked_logits[int(raw_logits.argmax())])), forced, jf))


# ------------------------------------------------------------------------------------ greedy
@torch.no_grad()
def generate_batch(model, tokenizer, prompts: list[list[int]], schemas: list[dict] | None,
                   grammar: GrammarCache | None, max_new_tokens: int,
                   forced_prefixes: list[list[int]] | None = None, tracer: Tracer | None = None
                   ) -> list[dict]:
    """Greedy decoding for one batch. schemas=None -> free-form. Returns per-row dicts with
    token ids, decoded text (stop token stripped), finished flag."""
    device = next(model.parameters()).device
    vocab = model.config.vocab_size
    stop_ids = {tokenizer.convert_tokens_to_ids(t) for t in STOP_TOKENS}
    B = len(prompts)
    constrained = schemas is not None
    matchers = [grammar.matcher(s) for s in schemas] if constrained else []
    forced = forced_prefixes or [[] for _ in range(B)]

    ids, mask = left_pad(prompts, tokenizer.pad_token_id, device)
    logits, cache, pos = prefill(model, ids, mask)
    out_tokens: list[list[int]] = [[] for _ in range(B)]
    finished = [False] * B
    for step in range(max_new_tokens):
        active = [b for b in range(B) if not finished[b]]
        if not active:
            break
        raw = logits.clone() if tracer else None
        if constrained:
            bm = legal_mask(matchers, active, vocab, device)
            xgr.apply_token_bitmask_inplace(logits, bm, indices=active)
        choice = logits.argmax(-1).tolist()
        next_tok = torch.full((B, 1), tokenizer.pad_token_id, dtype=torch.long, device=device)
        for b in active:
            forced_here = step < len(forced[b])
            t = forced[b][step] if forced_here else choice[b]
            if constrained and not torch.isfinite(logits[b, t]):
                raise ValueError(f"forced token {t} is illegal under the grammar at step {step}")
            if tracer:
                tracer.record(step, b, raw[b], logits[b] if constrained else None, t, out_tokens[b],
                              matchers[b] if constrained else None, forced_here)
            if constrained and not matchers[b].accept_token(t):
                raise RuntimeError(f"grammar rejected a token that passed the mask (row {b}, step {step})")
            out_tokens[b].append(t)
            next_tok[b, 0] = t
            if t in stop_ids:
                finished[b] = True
        mask = torch.cat([mask, torch.ones((B, 1), dtype=mask.dtype, device=device)], dim=1)
        logits, cache = decode_step(model, next_tok, mask, pos, cache)
        pos = pos + 1
    results = []
    for b in range(B):
        toks = out_tokens[b]
        body = toks[:-1] if finished[b] else toks
        results.append({"token_ids": toks, "raw_output": tokenizer.decode(body, skip_special_tokens=False),
                        "finished": finished[b], "n_generated_tokens": len(toks),
                        "grammar_terminated": matchers[b].is_terminated() if constrained else None})
    return results


def run(model, tokenizer, examples: list[dict], mode: str, max_new_tokens: int, batch_size: int,
        encode: Callable[[dict], list[int]], grammar: GrammarCache | None = None,
        skip: Callable[[str], bool] = lambda _id: False, on_result: Callable[[dict], None] | None = None,
        beam_width: int = 1, length_penalty: float = 1.0):
    """Generate for many examples (sorted by prompt length for efficient batching), yielding
    prediction rows. `skip` lets a resumable writer skip finished ids."""
    from src.beam_search import beam_search_batch

    todo = [e for e in examples if not skip(e["id"])]
    enc = {e["id"]: encode(e) for e in todo}
    todo.sort(key=lambda e: (len(enc[e["id"]]), e["id"]))
    cuda = torch.cuda.is_available()
    for i in range(0, len(todo), batch_size):
        batch = todo[i:i + batch_size]
        prompts = [enc[e["id"]] for e in batch]
        schemas = [e["schema"] for e in batch] if mode != "freeform" else None
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if mode == "constrained_beam":
            outs = beam_search_batch(model, tokenizer, prompts, schemas, grammar, beam_width,
                                     max_new_tokens, length_penalty)
        else:
            outs = generate_batch(model, tokenizer, prompts, schemas, grammar, max_new_tokens)
        if cuda:
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        for e, o in zip(batch, outs):
            row = {"id": e["id"], "mode": mode, **o, "batch_size": len(batch), "batch_latency_s": dt,
                   "latency_s": dt / len(batch), "prompt_tokens": len(enc[e["id"]])}
            if on_result:
                on_result(row)
            yield row
