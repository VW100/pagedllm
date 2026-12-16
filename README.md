# pagedllm

[![CI](https://github.com/VW100/pagedllm/actions/workflows/ci.yml/badge.svg)](https://github.com/VW100/pagedllm/actions/workflows/ci.yml)

A small LLM serving engine written from scratch in PyTorch and CUDA. It runs Qwen2.5 with the three ideas that make servers such as vLLM fast: a paged key/value cache ([Kwon et al., 2023](https://arxiv.org/abs/2309.06180)), continuous batching ([Orca, 2022](https://www.usenix.org/conference/osdi22/presentation/yu)) and speculative decoding ([Leviathan et al., 2023](https://arxiv.org/abs/2211.17192)).

On one Tesla T4, it serves 512 real questions 15 times faster than Hugging Face with fixed batches. For a single request, speculative decoding is up to 1.85 times faster than ordinary decoding.

![Output tokens per second](results/throughput.png)

| | At once | Tokens per second | Median time to finish |
|---|---|---|---|
| Hugging Face, fixed batches | 32 | 69 | 327 s |
| This engine, without the CUDA kernel or graphs | 128 | 275 | 65 s |
| This engine, without CUDA graphs | 128 | 1,029 | 16 s |
| This engine | 64 | 818 | 21 s |
| This engine | 128 | **1,054** | **16 s** |

All requests arrive together and only tokens that were asked for are counted. With fixed batches, every answer waits for the longest one in its batch, and that is where most of the gap comes from. The CUDA kernel makes the engine another 3.7 times faster. CUDA graphs add only about 2%, which is no more than the difference between two runs: with this many requests at once, the GPU is busy anyway.

**Sharing prefixes.** With 128 requests that begin with the same 1,500-token instructions, sharing cuts the total time from 45.5 s to 7.2 s, and the average wait for the first token from 21.2 s to 2.5 s.

**The CUDA kernel** takes 4 to 6 times less time than copying the cache together for PyTorch when 16 or more sequences run at once. For a single sequence with 2,048 cached tokens it is slower, probably because it gives each head only 128 threads and leaves much of the GPU idle.

![Time for one layer of attention](results/kernel.png)

**Same answers.** On Qwen2.5-1.5B, 42 of 48 greedy answers are identical to Hugging Face's. Across all 4,608 tokens, 6 differ. In each case the two best tokens were almost tied (at most 0.016 apart), so half-precision rounding decided.

### Speculative decoding, and why it was slow at first

A 0.5-billion-parameter model guesses ahead for a 3-billion one. Code and maths are predictable, so most guesses are accepted and decoding gets 1.8 times faster. For open-ended writing the best gain is 1.3 times, and guessing 8 tokens at a time makes it slower.

![Speed of speculative decoding](results/speculative.png)

My first version was slower than ordinary decoding in every setting (0.97 times at best). Fitting the timings of both versions shows what changed:

| Time per pass | First version | Now |
|---|---|---|
| Small model, one guess | 23 ms | 11 ms |
| Large model, checking all the guesses | 60 ms | 36 ms |
| Large model, ordinary decoding | 36 ms | 35 ms |

- **The small model was waiting for Python.** Launching hundreds of small GPU operations took longer than running them. Each decoding step is now recorded once as a CUDA graph and replayed with a single launch. The large model hardly gains from this, because its time really is spent on the GPU.
- **Checking guesses took a slow path.** It was treated like a new prompt, which copies the cache. Now each guess is a separate row in an ordinary decoding step, and all rows share the same cache blocks. Checking several guesses costs about the same as producing one token.

## How it works

**The problem.** To write the next token, a language model looks back at the keys and values of every earlier token. They are kept in a cache on the GPU. Nobody knows in advance how long an answer will be, so a simple server reserves room for the longest one and wastes most of it. It also processes requests in fixed batches, where short answers wait for the longest.

**Paged cache.** The cache is cut into blocks of 16 tokens. A sequence takes a new block only when it needs one, so it never holds more than 15 unused slots. Each full block is labelled with a hash of its text and everything before it. Requests that start with the same text find the same labels and share the blocks.

**Continuous batching.** Requests join and leave the batch at every step. When one finishes, the next starts immediately. If memory runs out, the newest request is paused and computed again later.

**The CUDA kernel.** PyTorch's attention needs each sequence's cache in one piece, and here it is scattered across blocks. Copying it together at every step is slow. [`paged_attention.cu`](csrc/paged_attention.cu) follows the block table and reads the cache where it is. Each GPU thread block handles one sequence and one attention head. Inside it, 4 groups of 32 threads each work on one cached token at a time, so reading a token is a single contiguous access.

**CUDA graphs.** A recorded graph only works for one batch size and one cache length. [`graphs.py`](pagedllm/graphs.py) keeps a small set of sizes and pads each batch up to the next one. The padding rows use a spare block that belongs to no request.

**Speculative decoding.** A small model guesses a few tokens ahead and the large model checks all of them in one pass. Guess `x` is accepted with probability `min(1, p(x) / q(x))`, where `p` is the large model and `q` the small one. After a rejection, the next token is drawn from what is left of `p` once `q` is removed. The output then follows exactly the large model's distribution.

| File | Contents |
|---|---|
| [`csrc/paged_attention.cu`](csrc/paged_attention.cu) | Attention over a paged cache |
| [`pagedllm/cache.py`](pagedllm/cache.py) | Block allocation, reference counts, prefix sharing |
| [`pagedllm/engine.py`](pagedllm/engine.py) | Scheduling, batching and pausing |
| [`pagedllm/model.py`](pagedllm/model.py) | Qwen2 and Qwen2.5, loading Hugging Face weights |
| [`pagedllm/graphs.py`](pagedllm/graphs.py) | Recording and replaying decoding steps |
| [`pagedllm/speculative.py`](pagedllm/speculative.py) | Speculative decoding |

## How it was tested

- The engine's answers match Hugging Face on small random models: one request at a time, batched, with and without prefix sharing, and with so little memory that requests get paused.
- The CUDA kernel matches PyTorch's attention.
- Replayed CUDA graphs match ordinary steps while batches grow, shrink and get paused.
- Thousands of speculative samples follow the large model's distribution.

The CPU tests run on every push, and the CUDA kernel is compiled there too. The 2 tests of the CUDA kernel need a GPU. All 18 tests passed on a Tesla T4 just before the benchmarks.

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
