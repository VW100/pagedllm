"""Records decoding steps as CUDA graphs.

Launching one decoding step from Python means hundreds of small GPU operations, and on small models
that takes longer than the operations themselves. A CUDA graph records them once and replays them
with a single launch. A graph has fixed shapes, so there is one for each size of batch and cache
table, recorded when first needed. Smaller batches are padded up to the next size.
"""
from __future__ import annotations

import torch

from .cache import PagedCache
from .model import MAX_LENGTH, Batch, Model

ROWS = (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128)


class DecodeGraphs:
    def __init__(self, model: Model, cache: PagedCache, spare_block: int, max_width: int):
        """Padding rows read and write `spare_block`, which must not belong to any sequence."""
        self.model, self.cache, self.spare = model, cache, spare_block
        self.max_width = min(max_width, MAX_LENGTH // cache.block_size)
        self.graphs, self.memory = {}, None

    def __call__(self, batch: Batch) -> torch.Tensor:
        """Same result as `model(batch, cache)` for a batch that adds one token per row."""
        count, width = batch.table.shape
        rows = next((r for r in ROWS if r >= count), None)
        columns = min(max(16, 1 << (width - 1).bit_length()), self.max_width)
        if rows is None or columns < width:
            return self.model(batch, self.cache)
        if (rows, columns) not in self.graphs:
            self.graphs[rows, columns] = self._record(rows, columns)
        graph, fixed, logits = self.graphs[rows, columns]
        self._fill(fixed, batch, count, width)
        graph.replay()
        return logits[:count]

    def _fill(self, fixed: Batch, batch: Batch, count: int, width: int):
        for name in ("tokens", "positions", "blocks", "slots", "lengths_tensor"):
            getattr(fixed, name)[:count].copy_(getattr(batch, name)[:count])
        fixed.table[:count, :width].copy_(batch.table[:count, :width])
        if count < len(fixed.tokens):  # padding rows: one token, kept in the spare block
            fixed.positions[count:], fixed.slots[count:], fixed.lengths_tensor[count:] = 0, 0, 1
            fixed.blocks[count:], fixed.table[count:, 0] = self.spare, self.spare

    def _record(self, rows: int, columns: int):
        device = self.model.embed_tokens.weight.device
        def zeros(*shape, dtype=torch.long):
            return torch.zeros(shape, dtype=dtype, device=device)
        length = columns * self.cache.block_size
        fixed = Batch(zeros(rows), zeros(rows), zeros(rows), zeros(rows), zeros(rows, columns, dtype=torch.int32),
                      [length] * rows, [1] * rows, zeros(rows, dtype=torch.int32))
        self._fill(fixed, fixed, 0, 0)
        self.model(fixed, self.cache)  # anything created on first use must exist before recording
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.memory):
            logits = self.model(fixed, self.cache)
        self.memory = self.memory or graph.pool()  # one graph runs at a time, so they can share memory
        return graph, fixed, logits
