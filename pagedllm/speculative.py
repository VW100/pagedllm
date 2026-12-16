"""Speculative decoding (Leviathan et al., 2023).

A small draft model guesses several tokens ahead and the large model checks them all in one pass.
Guesses are accepted or corrected so that the output follows exactly the large model's distribution.
"""
from __future__ import annotations

import torch

from .cache import PagedCache
from .graphs import DecodeGraphs
from .model import Batch, Model


class SingleSequence:
    """One sequence with a private cache that can be rolled back."""

    AT_ONCE = 16  # up to this many new tokens are processed as separate rows

    def __init__(self, model: Model, max_length: int, block_size: int = 16):
        self.model, self.size = model, block_size
        weight = model.embed_tokens.weight
        self.device, count = weight.device, -(-max_length // block_size)
        self.cache = PagedCache(model.config, count + 1, block_size, self.device, weight.dtype)  # 1 for padding
        self.graphs = DecodeGraphs(model, self.cache, count, count) if model.kernel == "cuda" else None
        self.table = torch.arange(count, dtype=torch.int32, device=self.device)[None]
        self.length, self.max_length = 0, count * block_size

    def feed(self, tokens: list[int]) -> torch.Tensor:
        """Appends tokens and returns the logits that follow each of them."""
        start, end = self.length, self.length + len(tokens)
        if end > self.max_length:
            raise ValueError("sequence is longer than the cache")
        pos, n = torch.arange(start, end, device=self.device), len(tokens)
        place = torch.tensor(tokens, device=self.device), pos, pos // self.size, pos % self.size
        table, self.length = self.table[:, :-(-end // self.size)], end
        if n <= self.AT_ONCE:
            # Each token becomes a row that shares the sequence's blocks and looks back only as far as
            # itself. The new keys and values are stored before any row is computed, so a single
            # decoding step gives the same result as processing the tokens in order.
            batch = Batch(*place, table.repeat(n, 1), list(range(start + 1, end + 1)), [1] * n, (pos + 1).int())
            return self.graphs(batch) if self.graphs else self.model(batch, self.cache)
        batch = Batch(*place, table, [end], [n], torch.tensor([end], dtype=torch.int32, device=self.device))
        return self.model(batch, self.cache, all_logits=True)

    def rollback(self, length: int):
        self.length = min(self.length, length)


def sequence_for(model: Model, length: int, role: str) -> SingleSequence:
    """An empty sequence. Reuses the last one if it is long enough, because its graphs take time to record."""
    kept = model.__dict__.setdefault("sequences", {})
    if role not in kept or kept[role].max_length < length:
        kept[role] = SingleSequence(model, max(length, 1024))
    kept[role].length = 0
    return kept[role]


def distribution(logits, temperature: float):
    """Next-token probabilities. Temperature 0 puts all probability on the best token."""
    if temperature == 0:
        return torch.nn.functional.one_hot(logits.argmax(-1), logits.shape[-1]).float()
    return torch.softmax(logits / temperature, -1)


def autoregressive(target: Model, prompt, max_new_tokens, temperature=0.0, stop=frozenset(), generator=None):
    """Ordinary decoding, one token per pass."""
    seq, output, feed = sequence_for(target, len(prompt) + max_new_tokens + 1, "target"), [], list(prompt)
    while len(output) < max_new_tokens:
        token = int(torch.multinomial(distribution(seq.feed(feed)[-1], temperature), 1, generator=generator))
        output.append(token)
        if token in stop:
            break
        feed = [token]
    return output


def speculative(target: Model, draft: Model, prompt, max_new_tokens, guesses=4, temperature=0.0, stop=frozenset(),
                generator=None):
    """Returns the output tokens and how many guesses were made and accepted."""
    room = len(prompt) + max_new_tokens + guesses + 2
    big, small = sequence_for(target, room, "target"), sequence_for(draft, room, "draft")
    tokens, output = list(prompt), []
    proposed = accepted = passes = 0
    if len(prompt) > 1:
        big.feed(tokens[:-1])
        small.feed(tokens[:-1])
    while len(output) < max_new_tokens:
        # 1. The draft model guesses ahead. It may be a token or two behind after the last round.
        drafted, q = [], []
        feed = tokens[small.length:]
        for _ in range(guesses):
            probs = distribution(small.feed(feed)[-1], temperature)
            q.append(probs)
            drafted.append(int(torch.multinomial(probs, 1, generator=generator)))
            feed = drafted[-1:]
        # 2. The large model scores every guess in one pass.
        p = distribution(big.feed(tokens[big.length:] + drafted)[-(guesses + 1):], temperature)
        passes += 1
        # 3. Accept each guess with probability min(1, p / q). At the first rejection, sample from
        #    what is left of p after removing q, which corrects the bias exactly.
        ids = torch.tensor(drafted, device=p.device)
        rows = torch.arange(guesses, device=p.device)
        q = torch.stack(q)
        keep = torch.rand(guesses, device=p.device, generator=generator) * q[rows, ids] < p[rows, ids]
        count = int(keep.long().cumprod(0).sum())
        if count < guesses:
            rest = (p[count] - q[count]).clamp(min=0)
            following = int(torch.multinomial(rest, 1, generator=generator))
        else:
            following = int(torch.multinomial(p[guesses], 1, generator=generator))
        proposed += guesses
        accepted += count
        new = drafted[:count] + [following]
        big.rollback(len(tokens) + count)
        small.rollback(len(tokens) + count)
        tokens += new
        for token in new:
            output.append(token)
            if token in stop or len(output) == max_new_tokens:
                return output, dict(proposed=proposed, accepted=accepted, passes=passes)
    return output, dict(proposed=proposed, accepted=accepted, passes=passes)
