"""Times one decode step of attention: the CUDA kernel against copying blocks together for PyTorch."""
import argparse
import time

import torch
from common import save

from pagedllm.kernels import cuda_kernel
from pagedllm.model import Attention, Batch, Config

p = argparse.ArgumentParser()
p.add_argument("--out", default="results/kernel.json")
args = p.parse_args()

c = Config(1, 1536, 1, 1, 12, 2, 128, 1e6, 1e-6, 8192, True)  # shape of Qwen2.5-1.5B
attention, size, rows = Attention(c), 16, []


class Pool:
    block_size = size


def timed(f, repeats=30):
    for _ in range(5):
        f()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        f()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeats * 1e3


for batch in (1, 16, 64):
    for length in (128, 512, 2048):
        width = length // size
        blocks = batch * width
        Pool.keys = [torch.randn(blocks, 2, size, 128, device="cuda", dtype=torch.float16)]
        Pool.values = [torch.randn(blocks, 2, size, 128, device="cuda", dtype=torch.float16)]
        q = torch.randn(batch, 12, 128, device="cuda", dtype=torch.float16)
        table = torch.randperm(blocks, device="cuda").view(batch, width).int()
        lengths = torch.full((batch,), length, dtype=torch.int32, device="cuda")
        b = Batch(None, None, None, None, table, [length] * batch, [1] * batch, lengths)
        with torch.inference_mode():
            mine = timed(lambda: cuda_kernel().decode_attention(q, Pool.keys[0], Pool.values[0], table, lengths, length))
            copy = timed(lambda: attention._decode_by_copying(q, 0, b, Pool))
        rows.append(dict(batch=batch, length=length, cuda_ms=mine, copy_ms=copy))
        print(rows[-1], flush=True)
save(args.out, dict(rows=rows))
