import random

import pytest
import torch
from conftest import greedy_reference, make_pair

from pagedllm import Engine, Request
from pagedllm.cache import BlockPool, OutOfBlocks
from pagedllm.speculative import SingleSequence


def prompts(count, rng, longest=60):
    return [[rng.randrange(97) for _ in range(rng.randrange(1, longest))] for _ in range(count)]


@pytest.mark.parametrize("seed", [0, 1])
def test_logits_match_hugging_face(tmp_path, seed):
    hf, model = make_pair(tmp_path, seed)
    ids = prompts(1, random.Random(seed), 80)[0] + [1, 2, 3]
    with torch.no_grad():
        want = hf(torch.tensor([ids])).logits[0]
    seq = SingleSequence(model, 128, block_size=8)
    split = len(ids) // 2  # the second half is computed on top of a cached first half
    got = torch.cat([seq.feed(ids[:split]), seq.feed(ids[split:-1]), seq.feed(ids[-1:])])
    torch.testing.assert_close(got, want, atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize("blocks,batch,share", [(400, 16, True), (400, 16, False), (26, 16, True), (400, 1, True)])
def test_output_does_not_depend_on_scheduling(pair, blocks, batch, share):
    """With plenty of memory, with so little that sequences are paused, or one at a time."""
    hf, model = pair
    rng = random.Random(1)
    requests = [Request(p, rng.randrange(1, 40)) for p in prompts(14, rng)]
    shared = [5] * 33
    requests += [Request(shared + p[:9], 12) for p in prompts(4, rng)]
    engine = Engine(model, blocks, block_size=4, max_batch=batch, share_prefixes=share)
    engine.run(requests)
    for r in requests:
        assert r.output == greedy_reference(hf, r.prompt, r.max_new_tokens)
    assert engine.pool.available == blocks and not any(engine.pool.refs)
    if blocks == 26:
        assert engine.stats["preemptions"] > 0
    assert (engine.stats["reused_tokens"] > 0) == share


def test_shared_prefix_is_computed_once(pair):
    _, model = pair
    engine = Engine(model, 200, block_size=4)
    system = list(range(40))
    requests = engine.run([Request(system + [50 + i, 60 + i], 4) for i in range(8)])
    assert [r.reused for r in requests] == [0] + [40] * 7


def test_stop_tokens_end_a_request(pair):
    hf, model = pair
    reference = greedy_reference(hf, [3, 1, 4], 20)
    stop = reference[7]
    out = Engine(model, 50).run([Request([3, 1, 4], 20, stop=frozenset([stop]))])[0].output
    assert out == reference[:reference.index(stop) + 1]


def test_requests_that_cannot_fit_are_refused(pair):
    with pytest.raises(ValueError):
        Engine(pair[1], 4, block_size=4).submit(Request([1] * 10, 10))


def test_pool_recycles_the_least_recently_used_prefix():
    pool = BlockPool(3, 2)
    blocks, keys = [], []
    for tokens in ([1, 2], [3, 4], [5, 6]):
        blocks.append(pool.allocate())
        keys.append(pool.chain_key(None, tokens))
        pool.publish(blocks[-1], keys[-1])
    with pytest.raises(OutOfBlocks):
        pool.allocate()
    for b in (blocks[1], blocks[0], blocks[2]):
        pool.release(b)
    assert pool.available == 3
    assert pool.match([1, 2, 9])[0] == [blocks[0]]       # back in use, so it cannot be recycled
    assert pool.allocate() == blocks[1]                  # idle for longest
    assert pool.match([3, 4, 9])[0] == []
    assert pool.match([5, 6])[0] == []                   # one token must be left to compute


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("hidden", [256, 512])  # head sizes 64 and 128
def test_cuda_kernel_matches_portable_attention(hidden):
    from pagedllm.kernels import cuda_kernel

    torch.manual_seed(0)
    b, heads, kv, dim, size = 7, 4, 2, hidden // 4, 16
    keys, values = (torch.randn(300, kv, size, dim, device="cuda", dtype=torch.float16) for _ in range(2))
    query = torch.randn(b, heads, dim, device="cuda", dtype=torch.float16)
    lengths = torch.tensor([1, 5, 16, 17, 100, 333, 640], dtype=torch.int32, device="cuda")
    table = torch.stack([torch.randperm(300)[:40] for _ in range(b)]).int().cuda()
    got = cuda_kernel().decode_attention(query, keys, values, table, lengths, 640)
    for row in range(b):
        n, blocks = int(lengths[row]), table[row].long()
        k, v = (t[blocks].transpose(0, 1).flatten(1, 2)[:, :n].repeat_interleave(heads // kv, 0).float() for t in (keys, values))
        want = torch.nn.functional.scaled_dot_product_attention(query[row].float()[:, None], k, v)[:, 0]
        torch.testing.assert_close(got[row].float(), want, atol=4e-3, rtol=4e-3)
