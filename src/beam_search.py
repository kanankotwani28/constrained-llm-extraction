"""Grammar-constrained beam search (custom; HF beam search knows nothing about grammar state).

Layout: B examples x W beams -> B*W rows (row = b*W + w). Each row owns
  * one GrammarMatcher (independent grammar state),
  * one KV-cache row (reordered with Cache.reorder_cache when beams are re-ranked),
  * its token history and cumulative log-probability.

Step t for example b:
  logp      = log_softmax(raw logits)                        (model probability, "raw" scoring)
  logp[~L]  = -inf  where L = tokens legal for that row's grammar state
  cand      = beam_score[b, w] + logp[b, w, v]   over (w, v)  -> top 2W, sorted by (-score, w*V + v)
              (the explicit index tie-break makes selection deterministic)
  - a stop-token candidate ranked < W closes a hypothesis: score / len**length_penalty
  - other candidates fill the W live beams; parents are forked (GrammarMatcher.fork) per child
Early stopping: an example is done once it has W finished hypotheses. At max_new_tokens the best
finished hypothesis wins; if none finished, the best live (truncated -> invalid) beam is returned.
Every surviving beam satisfies the grammar at every step by construction (asserted).
"""

from __future__ import annotations

import torch
import xgrammar as xgr

from src.constrained_decoder import (STOP_TOKENS, GrammarCache, decode_step, left_pad, legal_mask,
                                     prefill)

NEG_INF = float("-inf")


@torch.no_grad()
def beam_search_batch(model, tokenizer, prompts: list[list[int]], schemas: list[dict],
                      grammar: GrammarCache, beam_width: int, max_new_tokens: int,
                      length_penalty: float = 1.0, score_mode: str = "raw", return_all: bool = False
                      ) -> list[dict]:
    device = next(model.parameters()).device
    V = model.config.vocab_size
    W, B = beam_width, len(prompts)
    stop_ids = {tokenizer.convert_tokens_to_ids(t) for t in STOP_TOKENS}
    pad = tokenizer.pad_token_id

    ids, mask = left_pad(prompts, pad, device)
    logits, cache, pos = prefill(model, ids, mask)
    # expand every example to W rows
    cache.batch_repeat_interleave(W)
    logits = logits.repeat_interleave(W, 0)
    mask = mask.repeat_interleave(W, 0)
    pos = pos.repeat_interleave(W, 0)
    matchers = []
    for s in schemas:
        m = grammar.matcher(s)
        matchers.extend([m] + [m.fork() for _ in range(W - 1)])
    scores = torch.full((B, W), NEG_INF, device=device)
    scores[:, 0] = 0.0  # identical beams at t=0: only beam 0 is live, avoids W duplicates
    tokens: list[list[int]] = [[] for _ in range(B * W)]
    finished: list[list[tuple[float, float, list[int]]]] = [[] for _ in range(B)]
    done = [False] * B

    def norm(score: float, length: int) -> float:
        return score / (length ** length_penalty)

    for step in range(max_new_tokens):
        if all(done):
            break
        live_rows = [b * W + w for b in range(B) if not done[b] for w in range(W)
                     if scores[b, w] > NEG_INF]
        logp = torch.log_softmax(logits, -1)
        bm = legal_mask(matchers, live_rows, V, device)
        masked = logits.clone()
        xgr.apply_token_bitmask_inplace(masked, bm, indices=live_rows)
        if score_mode == "renormalized":
            logp = torch.log_softmax(masked, -1)
        else:
            logp = logp.masked_fill(torch.isinf(masked), NEG_INF)
        cand = (scores.view(-1, 1) + logp).view(B, W * V)
        k = min(4 * W, W * V)
        top_v, top_i = cand.topk(k, dim=-1)
        top_v, top_i = top_v.tolist(), top_i.tolist()

        parents, new_tokens, new_scores = [], [], []
        for b in range(B):
            if done[b]:
                parents.extend(range(b * W, b * W + W))
                new_tokens.extend([pad] * W)
                new_scores.extend([NEG_INF] * W)
                continue
            ranked = sorted(zip(top_v[b], top_i[b]), key=lambda x: (-x[0], x[1]))
            chosen = []
            for rank, (val, flat) in enumerate(ranked):
                if val == NEG_INF or len(chosen) == W:
                    break
                w, t = divmod(flat, V)
                row = b * W + w
                if t in stop_ids:
                    if rank < W:  # only a top-W ranked stop token closes a hypothesis
                        finished[b].append((norm(val, len(tokens[row]) + 1), val, tokens[row] + [t]))
                    continue
                chosen.append((row, t, val))
            if len(finished[b]) >= W or not chosen:
                done[b] = True
            while len(chosen) < W:  # pad with dead beams so shapes stay [B*W]
                chosen.append((b * W, pad, NEG_INF))
            for row, t, val in chosen:
                parents.append(row)
                new_tokens.append(t)
                new_scores.append(val if not done[b] else NEG_INF)

        # grammar state: fork every child except the last child of each parent, then advance
        last_use = {p: i for i, p in enumerate(parents)}
        new_matchers = [matchers[p] if last_use[p] == i else matchers[p].fork() for i, p in enumerate(parents)]
        for i, (m, t, s) in enumerate(zip(new_matchers, new_tokens, new_scores)):
            if s > NEG_INF and not m.accept_token(t):
                raise RuntimeError(f"beam row {i}: grammar rejected token {t} that passed the mask")
        matchers = new_matchers
        tokens = [tokens[p] + [t] if s > NEG_INF else list(tokens[p])
                  for p, t, s in zip(parents, new_tokens, new_scores)]
        scores = torch.tensor(new_scores, device=device).view(B, W)

        beam_idx = torch.tensor(parents, device=device)
        cache.reorder_cache(beam_idx)
        mask = torch.cat([mask[beam_idx], torch.ones((B * W, 1), dtype=mask.dtype, device=device)], 1)
        pos = pos[beam_idx]
        step_tok = torch.tensor(new_tokens, device=device).view(-1, 1)
        if all(done):
            break
        logits, cache = decode_step(model, step_tok, mask, pos, cache)
        pos = pos + 1

    out = []
    for b in range(B):
        hyps = sorted(finished[b], key=lambda h: (-h[0], h[2]))
        live = [(norm(scores[b, w].item(), max(1, len(tokens[b * W + w]))), scores[b, w].item(), tokens[b * W + w])
                for w in range(W) if scores[b, w] > NEG_INF]
        live.sort(key=lambda h: (-h[0], h[2]))
        if hyps:
            best, is_finished = hyps[0], True
        elif live:
            best, is_finished = live[0], False
        else:
            best, is_finished = (NEG_INF, NEG_INF, []), False
        toks = best[2]
        body = toks[:-1] if is_finished else toks
        row = {"token_ids": toks, "raw_output": tokenizer.decode(body, skip_special_tokens=False),
               "finished": is_finished, "n_generated_tokens": len(toks),
               "beam_score": best[1], "beam_score_normalized": best[0],
               "grammar_terminated": is_finished}
        if return_all:
            row["hypotheses"] = [{"text": tokenizer.decode(h[2][:-1]), "score": h[1], "norm": h[0]}
                                 for h in hyps[:W]]
        out.append(row)
    return out


def sequence_logprob(model, prompt: list[int], continuation: list[int]) -> float:
    """Exact model log-probability of a continuation (used to check beam scores in tests)."""
    device = next(model.parameters()).device
    ids = torch.tensor([prompt + continuation], device=device)
    with torch.no_grad():
        logits = model(input_ids=ids).logits[0].float()
    lp = torch.log_softmax(logits, -1)
    return float(sum(lp[len(prompt) - 1 + i, t] for i, t in enumerate(continuation)))

