"""Continuous batching: requests join and leave the running batch at every step."""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import torch

from .cache import BlockPool, OutOfBlocks, PagedCache
from .graphs import DecodeGraphs
from .model import MAX_LENGTH, Batch, Model


@dataclass(eq=False)
class Request:
    prompt: list[int]
    max_new_tokens: int = 128
    temperature: float = 0.0
    stop: frozenset = frozenset()
    output: list[int] = field(default_factory=list)
    # Filled in by the engine
    blocks: list[int] = field(default_factory=list)
    cached: int = 0              # tokens whose keys and values are in the cache
    chain: bytes | None = None   # identifies the last full block, for prefix sharing
    reused: int = 0              # prompt tokens served from shared blocks
    submitted: float = 0.0
    first_token: float = 0.0
    finished: float = 0.0

    @property
    def tokens(self) -> list[int]:
        return self.prompt + self.output

    @property
    def length(self) -> int:
        return len(self.prompt) + len(self.output)


class Engine:
    def __init__(self, model: Model, num_blocks: int, block_size: int = 16, max_batch: int = 64,
                 prefill_budget: int = 4096, share_prefixes: bool = True, seed: int = 0, graphs: bool | None = None):
        """`graphs` replays decoding steps as CUDA graphs. By default they are used whenever the CUDA kernel is."""
        weight = model.embed_tokens.weight
        self.model, self.device = model, weight.device
        self.pool = BlockPool(num_blocks, block_size, share_prefixes)
        self.cache = PagedCache(model.config, num_blocks + 1, block_size, self.device, weight.dtype)  # 1 for padding
        use_graphs = model.kernel == "cuda" if graphs is None else graphs
        self.graphs = DecodeGraphs(model, self.cache, num_blocks, num_blocks) if use_graphs else None
        self.block_size, self.max_batch, self.prefill_budget = block_size, max_batch, prefill_budget
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.generator = torch.Generator(self.device).manual_seed(seed)
        self.stats = dict(prefill_steps=0, decode_steps=0, preemptions=0, reused_tokens=0, peak_batch=0)

    def submit(self, request: Request):
        total = len(request.prompt) + request.max_new_tokens
        if not request.prompt or total > min(self.pool.num_blocks * self.block_size, MAX_LENGTH):
            raise ValueError("the prompt is empty or the request can never fit in the cache")
        request.submitted = time.perf_counter()
        self.waiting.append(request)

    def run(self, requests) -> list[Request]:
        """Submits everything and steps until all requests are finished."""
        for r in requests:
            self.submit(r)
        while self.waiting or self.running:
            self.step()
        return requests

    def step(self) -> list[Request]:
        """Runs the model once. Returns the requests that finished."""
        batch = self._admit()
        if batch:
            self.stats["prefill_steps"] += 1
        else:
            batch = self._extend()
            self.stats["decode_steps"] += 1
        self.stats["peak_batch"] = max(self.stats["peak_batch"], len(self.running))
        packed = self._pack(batch)
        logits = self.graphs(packed) if self.graphs and packed.decode else self.model(packed, self.cache)
        tokens = self._sample(logits, batch)
        now, done = time.perf_counter(), []
        for request, token in zip(batch, tokens):
            self._record(request)
            request.output.append(token)
            request.first_token = request.first_token or now
            if len(request.output) >= request.max_new_tokens or token in request.stop:
                request.finished = now
                self._release(request)
                self.running.remove(request)
                done.append(request)
        return done

    # ------------------------------------------------------------------ scheduling
    def _admit(self) -> list[Request]:
        """Starts waiting requests while there is room for them."""
        admitted, budget, in_progress = [], self.prefill_budget, set()
        while self.waiting and len(self.running) < self.max_batch:
            request = self.waiting[0]
            tokens = request.tokens
            blocks, chain = self.pool.match(tokens)
            cached = len(blocks) * self.block_size
            fresh = -(-len(tokens) // self.block_size) - len(blocks)
            # If another prompt in this step is about to compute the same block, wait and share it.
            following = tokens[cached:cached + self.block_size]
            key = self.pool.chain_key(chain, following) if len(following) == self.block_size else None
            # Keep one spare block per running sequence, so that new arrivals do not force preemption.
            fits = fresh + len(self.running) <= self.pool.available or not self.running
            if not fits or (admitted and len(tokens) - cached > budget) or (self.pool.share and key in in_progress):
                for b in blocks:
                    self.pool.release(b)
                break
            self.waiting.popleft()
            request.blocks = blocks + [self.pool.allocate() for _ in range(fresh)]
            request.cached, request.chain = cached, chain
            if not request.output:
                request.reused = cached
                self.stats["reused_tokens"] += cached
            in_progress.add(key)
            budget -= len(tokens) - cached
            admitted.append(request)
            self.running.append(request)
        return admitted

    def _extend(self) -> list[Request]:
        """Gives each running sequence room for one more token, pausing the newest if memory runs out."""
        for request in list(self.running):
            if request not in self.running:
                continue  # paused earlier in this loop
            while len(request.blocks) * self.block_size < request.length:
                try:
                    request.blocks.append(self.pool.allocate())
                except OutOfBlocks:
                    victim = self.running.pop()
                    self._release(victim)
                    self.waiting.appendleft(victim)
                    self.stats["preemptions"] += 1
                    if victim is request:
                        break
        return list(self.running)

    def _release(self, request: Request):
        # Later blocks first, so that the start of a prompt is the last thing to be recycled.
        for block in reversed(request.blocks):
            self.pool.release(block)
        request.blocks, request.cached, request.chain = [], 0, None

    def _record(self, request: Request):
        """Notes that every token so far is cached, and publishes blocks that became full."""
        size, tokens = self.block_size, None
        for i in range(request.cached // size, request.length // size):
            tokens = tokens or request.tokens
            request.chain = self.pool.chain_key(request.chain, tokens[i * size:(i + 1) * size])
            self.pool.publish(request.blocks[i], request.chain)
        request.cached = request.length

    # ------------------------------------------------------------------ tensors
    def _pack(self, batch: list[Request]) -> Batch:
        tokens, positions, blocks, new = [], [], [], []
        table = np.zeros((len(batch), max(len(r.blocks) for r in batch)), dtype=np.int32)
        for row, r in enumerate(batch):
            start, end = r.cached, r.length
            tokens += r.tokens[start:] if end - start > 1 or not r.output else r.output[-1:]
            positions += range(start, end)
            blocks += [r.blocks[p // self.block_size] for p in range(start, end)]
            table[row, :len(r.blocks)] = r.blocks
            new.append(end - start)
        pos = np.asarray(positions)
        ints = np.stack([np.asarray(tokens), pos, np.asarray(blocks), pos % self.block_size])
        ints = torch.from_numpy(ints).to(self.device)
        lengths = [r.length for r in batch]
        return Batch(*ints, torch.from_numpy(table).to(self.device), lengths, new,
                     torch.tensor(lengths, dtype=torch.int32, device=self.device))

    def _sample(self, logits, batch) -> list[int]:
        choice = logits.argmax(-1)
        if any(r.temperature > 0 for r in batch):
            heat = torch.tensor([r.temperature for r in batch], device=self.device)
            probs = torch.softmax(logits / heat.clamp(min=1e-5)[:, None], -1)
            choice = torch.where(heat > 0, torch.multinomial(probs, 1, generator=self.generator)[:, 0], choice)
        return choice.tolist()
