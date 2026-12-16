"""Speculative decoding (Leviathan et al., 2023).

A small draft model guesses several tokens ahead and the large model checks them all in one pass.
Guesses are accepted or corrected so that the output follows exactly the large model's distribution.
"""
from __future__ import annotations

import torch

from .cache import PagedCache
from .model import Batch, Model


class SingleSequence:
    """One sequence with a private cache that can be rolled back."""

    def __init__(self, model: Model, max_length: int, block_size: int = 16):
        self.model, self.size = model, block_size
        weight = model.embed_tokens.weight
        self.device, count = weight.device, -(-max_length // block_size)
        self.cache = PagedCache(model.config, count, block_size, self.device, weight.dtype)
        self.table = torch.arange(count, dtype=torch.int32, device=self.device)[None]
        self.length, self.max_length = 0, count * block_size

    def feed(self, tokens: list[int]) -> torch.Tensor:
        """Appends tokens and returns the logits that follow each of them."""
        start, end = self.length, self.length + len(tokens)
        if end > self.max_length:
            raise ValueError("sequence is longer than the cache")
        pos = torch.arange(start, end, device=self.device)
        batch = Batch(torch.tensor(tokens, device=self.device), pos, pos // self.size, pos % self.size,
                      self.table[:, :-(-end // self.size)], [end], [len(tokens)],
                      torch.tensor([end], dtype=torch.int32, device=self.device))
        self.length = end
        return self.model(batch, self.cache, all_logits=True)

    def rollback(self, length: int):
        self.length = min(self.length, length)


def distribution(logits, temperature: float):
    """Next-token probabilities. Temperature 0 puts all probability on the best token."""
    if temperature == 0:
        return torch.nn.functional.one_hot(logits.argmax(-1), logits.shape[-1]).float()
    return torch.softmax(logits / temperature, -1)


def autoregressive(target: Model, prompt, max_new_tokens, temperature=0.0, stop=frozenset(), generator=None):
    """Ordinary decoding, one token per pass."""
    seq, output, feed = SingleSequence(target, len(prompt) + max_new_tokens + 1), [], list(prompt)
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
    big, small = SingleSequence(target, room), SingleSequence(draft, room)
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
