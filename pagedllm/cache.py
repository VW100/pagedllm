"""Paged key/value cache with reference counting and prefix sharing.

A conventional cache reserves room for the longest possible answer for every sequence. This one
hands out small fixed-size blocks as sequences grow, so almost no memory is wasted, and lets
sequences with the same beginning share blocks.
"""
from __future__ import annotations

import hashlib
from array import array
from collections import OrderedDict

import torch


class OutOfBlocks(Exception):
    pass


class BlockPool:
    """Tracks which blocks are in use. Finished full blocks stay available for reuse until needed."""

    def __init__(self, num_blocks: int, block_size: int, share_prefixes: bool = True):
        self.block_size, self.num_blocks, self.share = block_size, num_blocks, share_prefixes
        self.free = list(range(num_blocks - 1, -1, -1))
        self.refs = [0] * num_blocks
        self.key_of: dict[int, bytes] = {}              # block -> content key
        self.by_key: dict[bytes, int] = {}              # content key -> block
        self.idle: OrderedDict[int, None] = OrderedDict()  # unused but still holding a known prefix

    @property
    def available(self) -> int:
        return len(self.free) + len(self.idle)

    def allocate(self) -> int:
        if self.free:
            block = self.free.pop()
        elif self.idle:
            block, _ = self.idle.popitem(last=False)  # least recently used
            del self.by_key[self.key_of.pop(block)]
        else:
            raise OutOfBlocks
        self.refs[block] = 1
        return block

    def release(self, block: int):
        self.refs[block] -= 1
        if self.refs[block] == 0:
            if block in self.key_of:
                self.idle[block] = None
            else:
                self.free.append(block)

    @staticmethod
    def chain_key(previous: bytes | None, tokens) -> bytes:
        """Identifies a block by its own tokens and everything before it."""
        return hashlib.sha256((previous or b"") + array("q", tokens).tobytes()).digest()

    def publish(self, block: int, key: bytes):
        """Makes a full block findable by later sequences."""
        if self.share and key not in self.by_key and block not in self.key_of:
            self.key_of[block], self.by_key[key] = key, block

    def match(self, tokens) -> tuple[list[int], bytes | None]:
        """Takes references to the longest run of cached blocks that starts `tokens`.

        At least one token is always left over, because the model must run to produce an output.
        """
        blocks, key = [], None
        if not self.share:
            return blocks, key
        size = self.block_size
        for start in range(0, (len(tokens) - 1) // size * size, size):
            candidate = self.chain_key(key, tokens[start:start + size])
            block = self.by_key.get(candidate)
            if block is None:
                break
            if self.refs[block] == 0:
                del self.idle[block]
            self.refs[block] += 1
            blocks.append(block)
            key = candidate
        return blocks, key


class PagedCache:
    """Storage for every layer: [block][kv head][slot][dimension]."""

    def __init__(self, config, num_blocks, block_size, device, dtype):
        shape = (num_blocks, config.kv_heads, block_size, config.head_dim)
        self.block_size = block_size
        self.keys = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(config.layers)]
        self.values = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(config.layers)]

    def write(self, layer, blocks, slots, k, v):
        """k and v are (tokens, kv heads, dimension); blocks and slots give each token's place."""
        self.keys[layer][blocks, :, slots] = k
        self.values[layer][blocks, :, slots] = v

    def read(self, layer, blocks):
        """Copies whole blocks into (kv heads, tokens, dimension) tensors."""
        def join(pool):
            return pool[blocks].transpose(0, 1).flatten(1, 2)
        return join(self.keys[layer]), join(self.values[layer])
