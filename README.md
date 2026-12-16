# pagedllm

[![CI](https://github.com/VW100/pagedllm/actions/workflows/ci.yml/badge.svg)](https://github.com/VW100/pagedllm/actions/workflows/ci.yml)

A small LLM serving engine written from scratch in PyTorch and CUDA. It runs Qwen2.5 with the three ideas that make servers such as vLLM fast: a paged key/value cache ([Kwon et al., 2023](https://arxiv.org/abs/2309.06180)), continuous batching ([Orca, 2022](https://www.usenix.org/conference/osdi22/presentation/yu)) and speculative decoding ([Leviathan et al., 2023](https://arxiv.org/abs/2211.17192)).

On one Tesla T4, it serves 512 real questions 14.7 times faster than Hugging Face with fixed batches.

![Output tokens per second](results/throughput.png)

| | At once | Tokens per second | Median time to finish |
|---|---|---|---|
| Hugging Face, fixed batches | 32 | 72 | 313 s |
| This engine, without the CUDA kernel | 64 | 295 | 64 s |
| This engine | 64 | 792 | 21 s |
| This engine | 128 | **1,056** | **15 s** |

All requests arrive together and only tokens that were asked for are counted. With fixed batches, every answer waits for the longest one in its batch, and that is where most of the gap comes from. The CUDA kernel makes the same engine another 2.7 times faster.

**Sharing prefixes.** With 128 requests that begin with the same 1,500-token instructions, sharing cuts the total time from 44.3 s to 6.9 s, and the average wait for the first token from 20.8 s to 2.5 s.

**The CUDA kernel** takes 4 to 6 times less time than copying the cache together for PyTorch when 16 or more sequences run at once. For a single sequence with 2,048 cached tokens it is slower, probably because it gives each head only 128 threads and leaves much of the GPU idle.

![Time for one layer of attention](results/kernel.png)

**Same answers.** On Qwen2.5-1.5B, 42 of 48 greedy answers are identical to Hugging Face's. Across all 4,608 tokens, 6 differ. In each case the two best tokens were almost tied (at most 0.016 apart), so half-precision rounding decided.

### What did not work: speculative decoding is not faster here

It is correct, and for code the small model's guesses are accepted 80% of the time (with 4 guesses per round). It is still slower than ordinary decoding in every setting I tried.

![Speed of speculative decoding](results/speculative.png)

Fitting the timings shows why. One pass takes 24 ms for the small model and 36 ms for the large one. The large model is 6 times bigger, but both cost about 1 ms per layer. That time is spent in Python, launching work on the GPU, and not in the GPU itself. So the small model is not cheap enough for its guesses to pay off. The fix is to record a whole decoding step once as a CUDA graph and replay it, which should also speed up the main engine. That is the next thing to build.

## How it works

**The problem.** To write the next token, a language model looks back at the keys and values of every earlier token. They are kept in a cache on the GPU. Nobody knows in advance how long an answer will be, so a simple server reserves room for the longest one and wastes most of it. It also processes requests in fixed batches, where short answers wait for the longest.

**Paged cache.** The cache is cut into blocks of 16 tokens. A sequence takes a new block only when it needs one, so it never holds more than 15 unused slots. Each full block is labelled with a hash of its text and everything before it. Requests that start with the same text find the same labels and share the blocks.

**Continuous batching.** Requests join and leave the batch at every step. When one finishes, the next starts immediately. If memory runs out, the newest request is paused and computed again later.

**The CUDA kernel.** PyTorch's attention needs each sequence's cache in one piece, and here it is scattered across blocks. Copying it together at every step is slow. [`paged_attention.cu`](csrc/paged_attention.cu) follows the block table and reads the cache where it is. Each GPU thread block handles one sequence and one attention head. Inside it, 4 groups of 32 threads each work on one cached token at a time, so reading a token is a single contiguous access.

**Speculative decoding.** A small model guesses a few tokens ahead and the large model checks all of them in one pass. Guess `x` is accepted with probability `min(1, p(x) / q(x))`, where `p` is the large model and `q` the small one. After a rejection, the next token is drawn from what is left of `p` once `q` is removed. The output then follows exactly the large model's distribution.

| File | Contents |
|---|---|
| [`csrc/paged_attention.cu`](csrc/paged_attention.cu) | Attention over a paged cache |
| [`pagedllm/cache.py`](pagedllm/cache.py) | Block allocation, reference counts, prefix sharing |
| [`pagedllm/engine.py`](pagedllm/engine.py) | Scheduling, batching and pausing |
| [`pagedllm/model.py`](pagedllm/model.py) | Qwen2 and Qwen2.5, loading Hugging Face weights |
| [`pagedllm/speculative.py`](pagedllm/speculative.py) | Speculative decoding |

## How it was tested

- The engine's answers match Hugging Face on small random models: one request at a time, batched, with and without prefix sharing, and with so little memory that requests get paused.
- The CUDA kernel matches PyTorch's attention.
- Thousands of speculative samples follow the large model's distribution.

The CPU tests run on every push, and the CUDA kernel is compiled there too. The 2 tests of the CUDA kernel need a GPU. All 17 tests passed on a Tesla T4 just before the benchmarks.

## Run it

```python
from pagedllm import Engine, Model, Request

model = Model.load("path/to/Qwen2.5-1.5B-Instruct")      # compiles the CUDA kernel on first use
engine = Engine(model, num_blocks=4096)                  # room for 65,536 tokens
done = engine.run([Request(prompt=token_ids, max_new_tokens=128)])
print(done[0].output)
```

```
pip install -e ".[dev,bench]"
python -m pytest
PYTHONPATH=. python bench/throughput.py     # also: kernel, agreement, prefix, speculative
python scripts/plots.py
```

Compiling the kernel needs `nvcc` from the same CUDA version as PyTorch.

## Limits

- The comparison is with fixed batches in arrival order, which is a simple baseline. Production servers such as vLLM would be much closer, or faster. I have not compared with them.
- Answer lengths are fixed in advance to those of the human answers in the [Dolly](https://huggingface.co/datasets/databricks/databricks-dolly-15k) dataset, so that every system produces the same number of tokens.
- Speculative decoding handles one sequence at a time and is not part of the batched engine.
- A sequence can be at most 8,192 tokens long, question and answer together, because the table of position rotations is built for that many positions.
- One GPU, half precision, and Qwen2 or Qwen2.5 models only.

MIT licence.
