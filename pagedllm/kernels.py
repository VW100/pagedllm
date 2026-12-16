"""Loads the CUDA kernel, compiling it on first use."""
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def cuda_kernel():
    from torch.utils.cpp_extension import load

    source = Path(__file__).resolve().parents[1] / "csrc" / "paged_attention.cu"
    return load(name="paged_attention_cuda", sources=[str(source)], extra_cuda_cflags=["-O3", "--use_fast_math"])
