"""A controllable 'language model' over the real Qwen vocabulary for decoding-algorithm tests.

Next-token probabilities come from a trie of weighted token sequences: P(child | prefix) is the
weight of sequences through child divided by the weight through prefix. This makes it possible to
build a case where greedy commits to a locally likely but globally worse token.
"""

from types import SimpleNamespace

import torch

PROMPT_ID = 0  # token id used for (ignored) prompt positions


class ToyCache:
    """Per-row generated-token history; supports the Cache methods the decoders call."""

    def __init__(self, rows):
        self.hist = [[] for _ in range(rows)]

    def batch_repeat_interleave(self, n):
        self.hist = [list(h) for h in self.hist for _ in range(n)]

    def reorder_cache(self, idx):
        self.hist = [list(self.hist[i]) for i in idx.tolist()]

    def get_seq_length(self):
        return 0


class TrieLM(torch.nn.Module):
    def __init__(self, sequences: dict[tuple[int, ...], float], vocab: int, floor_logit: float = -30.0):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.config = SimpleNamespace(vocab_size=vocab)
        self.vocab = vocab
        self.floor = floor_logit
        self.seqs = sequences

    def next_logits(self, prefix: list[int]) -> torch.Tensor:
        weights: dict[int, float] = {}
        n = len(prefix)
        for seq, w in self.seqs.items():
            if len(seq) > n and list(seq[:n]) == prefix:
                weights[seq[n]] = weights.get(seq[n], 0.0) + w
        logits = torch.full((self.vocab,), self.floor)
        total = sum(weights.values())
        for t, w in weights.items():
            logits[t] = torch.log(torch.tensor(w / total))
        return logits

    def forward(self, input_ids, attention_mask=None, position_ids=None, cache=None, use_cache=True,
                logits_to_keep=0):
        """Prompt tokens are PROMPT_ID and ignored. Without a cache (prefill / full-sequence scoring)
        logits are returned for every position; with a cache, for the newly fed token."""
        if not isinstance(cache, ToyCache):
            cache = ToyCache(input_ids.shape[0])
            rows = []
            for b, seq in enumerate(input_ids.tolist()):
                per_pos = []
                for t in seq:
                    if t != PROMPT_ID:
                        cache.hist[b].append(t)
                    per_pos.append(self.next_logits(cache.hist[b]))
                rows.append(torch.stack(per_pos))
            return SimpleNamespace(logits=torch.stack(rows), cache=cache)
        for i, t in enumerate(input_ids[:, -1].tolist()):
            cache.hist[i].append(t)
        logits = torch.stack([self.next_logits(h) for h in cache.hist]).unsqueeze(1)
        return SimpleNamespace(logits=logits, cache=cache)
