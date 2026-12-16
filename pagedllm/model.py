"""Qwen2 and Qwen2.5, written to run on a paged cache.

Tokens from all sequences are packed into one flat list with no padding. A step either fills in
new prompts (any number of tokens per sequence) or extends every sequence by one token.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .cache import PagedCache


@dataclass
class Config:
    vocab: int
    hidden: int
    mlp: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    rope_theta: float
    norm_eps: float
    max_length: int
    tied: bool

    @classmethod
    def from_hf(cls, c: dict) -> "Config":
        theta = c.get("rope_theta") or (c.get("rope_parameters") or {}).get("rope_theta", 10000.0)
        return cls(c["vocab_size"], c["hidden_size"], c["intermediate_size"], c["num_hidden_layers"],
                   c["num_attention_heads"], c["num_key_value_heads"], c["hidden_size"] // c["num_attention_heads"],
                   theta, c["rms_norm_eps"], c["max_position_embeddings"], c.get("tie_word_embeddings", False))


@dataclass
class Batch:
    """One step's work. `table` lists each sequence's blocks; `lengths` counts tokens including new ones."""
    tokens: torch.Tensor
    positions: torch.Tensor
    blocks: torch.Tensor        # where each new token's key and value go
    slots: torch.Tensor
    table: torch.Tensor
    lengths: list[int]
    new_tokens: list[int]
    lengths_tensor: torch.Tensor

    @property
    def decode(self) -> bool:
        return all(n == 1 for n in self.new_tokens)


MAX_LENGTH = 8192  # tokens in one sequence


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(dim)), eps

    def forward(self, x):
        y = x.float()
        return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def rotate(x, cos, sin):
    """Rotary position embedding on (tokens, heads, dimension)."""
    a, b = x.float().chunk(2, dim=-1)
    return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.q_proj = nn.Linear(c.hidden, c.heads * c.head_dim, bias=True)
        self.k_proj = nn.Linear(c.hidden, c.kv_heads * c.head_dim, bias=True)
        self.v_proj = nn.Linear(c.hidden, c.kv_heads * c.head_dim, bias=True)
        self.o_proj = nn.Linear(c.heads * c.head_dim, c.hidden, bias=False)

    def forward(self, x, layer, batch: Batch, cache: PagedCache, rope, kernel):
        c, n = self.c, len(x)
        q = rotate(self.q_proj(x).view(n, c.heads, c.head_dim), *rope)
        k = rotate(self.k_proj(x).view(n, c.kv_heads, c.head_dim), *rope)
        v = self.v_proj(x).view(n, c.kv_heads, c.head_dim)
        cache.write(layer, batch.blocks, batch.slots, k, v)
        if batch.decode and kernel == "cuda":
            from .kernels import cuda_kernel
            out = cuda_kernel().decode_attention(q.contiguous(), cache.keys[layer], cache.values[layer], batch.table,
                                                 batch.lengths_tensor, max(batch.lengths))
        elif batch.decode:
            out = self._decode_by_copying(q, layer, batch, cache)
        else:
            out = self._prefill(q, k, v, layer, batch, cache)
        return self.o_proj(out.reshape(n, -1))

    def _expand(self, t):
        """Repeats each key/value head for the query heads that share it."""
        return t.repeat_interleave(self.c.heads // self.c.kv_heads, dim=-3)

    def _decode_by_copying(self, q, layer, batch, cache):
        """Portable version: copies every sequence's blocks into one padded tensor first."""
        b, width = batch.table.shape
        def join(pool):
            return pool[batch.table.long()].transpose(1, 2).flatten(2, 3)  # (b, kv heads, tokens, dim)
        slots = torch.arange(width * cache.block_size, device=q.device)
        mask = (slots[None] < batch.lengths_tensor[:, None])[:, None, None]
        out = F.scaled_dot_product_attention(q[:, :, None], self._expand(join(cache.keys[layer])),
                                             self._expand(join(cache.values[layer])), attn_mask=mask)
        return out[:, :, 0]

    def _prefill(self, q, k, v, layer, batch, cache):
        outputs, start = [], 0
        for row, (length, new) in enumerate(zip(batch.lengths, batch.new_tokens)):
            part = slice(start, start + new)
            start += new
            qs, ks, vs = (t[part].transpose(0, 1) for t in (q, k, v))
            old, mask = length - new, None
            if old:
                blocks = batch.table[row, :-(-old // cache.block_size)].long()
                old_k, old_v = cache.read(layer, blocks)
                ks, vs = torch.cat([old_k[:, :old], ks], 1), torch.cat([old_v[:, :old], vs], 1)
                mask = torch.ones(new, length, dtype=torch.bool, device=q.device).tril(old)
            out = F.scaled_dot_product_attention(qs[None], self._expand(ks)[None], self._expand(vs)[None],
                                                 attn_mask=mask, is_causal=mask is None and new > 1)
            outputs.append(out[0].transpose(0, 1))
        return torch.cat(outputs)


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.input_layernorm, self.post_attention_layernorm = RMSNorm(c.hidden, c.norm_eps), RMSNorm(c.hidden, c.norm_eps)
        self.self_attn = Attention(c)
        self.mlp = nn.ModuleDict(dict(gate_proj=nn.Linear(c.hidden, c.mlp, bias=False),
                                      up_proj=nn.Linear(c.hidden, c.mlp, bias=False),
                                      down_proj=nn.Linear(c.mlp, c.hidden, bias=False)))

    def forward(self, x, *args):
        x = x + self.self_attn(self.input_layernorm(x), *args)
        h, m = self.post_attention_layernorm(x), self.mlp
        return x + m["down_proj"](F.silu(m["gate_proj"](h)) * m["up_proj"](h))


class Model(nn.Module):
    def __init__(self, config: Config, kernel: str = "copy"):
        super().__init__()
        self.config, self.kernel = config, kernel
        self.embed_tokens = nn.Embedding(config.vocab, config.hidden)
        self.layers = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = RMSNorm(config.hidden, config.norm_eps)
        self.lm_head = nn.Linear(config.hidden, config.vocab, bias=False)
        if config.tied:
            self.lm_head.weight = self.embed_tokens.weight
        self._rope = None

    def _rotations(self, positions):
        if self._rope is None:
            d = self.config.head_dim
            freq = self.config.rope_theta ** (-torch.arange(0, d, 2, device=positions.device).float() / d)
            angles = torch.arange(min(self.config.max_length, MAX_LENGTH), device=positions.device).float()[:, None] * freq
            self._rope = angles.cos()[:, None], angles.sin()[:, None]
        return self._rope[0][positions], self._rope[1][positions]

    @torch.inference_mode()
    def forward(self, batch: Batch, cache: PagedCache, all_logits: bool = False):
        """Returns logits for the last new token of each sequence, or for every token."""
        x, rope = self.embed_tokens(batch.tokens), self._rotations(batch.positions)
        for i, layer in enumerate(self.layers):
            x = layer(x, i, batch, cache, rope, self.kernel)
        if not all_logits and not batch.decode:
            x = x[torch.tensor(batch.new_tokens, device=x.device).cumsum(0) - 1]
        return self.lm_head(self.norm(x)).float()

    @classmethod
    def load(cls, folder, device="cuda", dtype=torch.float16, kernel=None) -> "Model":
        """Loads a Hugging Face checkpoint folder."""
        from safetensors.torch import load_file

        folder = Path(folder)
        config = Config.from_hf(json.loads((folder / "config.json").read_text()))
        with torch.device("meta"):
            model = cls(config, kernel or ("cuda" if str(device).startswith("cuda") else "copy"))
        weights = {}
        for file in sorted(folder.glob("*.safetensors")):
            for name, t in load_file(file, device=str(device)).items():
                weights[name.removeprefix("model.")] = t.to(dtype)
        if config.tied:
            weights["lm_head.weight"] = weights["embed_tokens.weight"]
        model.load_state_dict(weights, assign=True, strict=True)
        return model.eval().requires_grad_(False)
