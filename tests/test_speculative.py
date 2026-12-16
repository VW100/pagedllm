import random

import pytest
import torch
from conftest import greedy_reference, make_pair

from pagedllm.speculative import autoregressive, distribution, speculative


@pytest.mark.parametrize("guesses", [1, 3, 6])
def test_greedy_output_is_unchanged(tmp_path, guesses):
    hf, target = make_pair(tmp_path, 0)
    _, draft = make_pair(tmp_path, 1, hidden=32, layers=1)
    rng = random.Random(guesses)
    for length in (1, 2, 17):
        prompt = [rng.randrange(97) for _ in range(length)]
        want = greedy_reference(hf, prompt, 25)
        assert autoregressive(target, prompt, 25) == want
        assert speculative(target, draft, prompt, 25, guesses)[0] == want


def test_a_perfect_draft_is_always_accepted(tmp_path):
    _, target = make_pair(tmp_path, 0)
    out, stats = speculative(target, target, [1, 2, 3], 30, guesses=4)
    assert stats["accepted"] == stats["proposed"] and stats["passes"] == 6 and len(out) == 30


def test_sampling_follows_the_target_distribution(tmp_path):
    """Draws two tokens many times and compares their joint frequencies with the exact values."""
    _, target = make_pair(tmp_path, 0, vocab=5)
    _, draft = make_pair(tmp_path, 1, vocab=5, hidden=32, layers=1)
    from pagedllm.speculative import SingleSequence

    prompt, heat, gen, draws = [1, 2, 3], 1.5, torch.Generator().manual_seed(0), 4000
    exact = torch.zeros(5, 5)
    first = distribution(SingleSequence(target, 8).feed(prompt)[-1], heat)
    for a in range(5):
        exact[a] = first[a] * distribution(SingleSequence(target, 8).feed(prompt + [a])[-1], heat)
    counts, stats = torch.zeros(5, 5), None
    for _ in range(draws):
        out, stats = speculative(target, draft, prompt, 2, guesses=2, temperature=heat, generator=gen)
        counts[out[0], out[1]] += 1
    expected = exact * draws
    chi2 = float(((counts - expected) ** 2 / expected.clamp(min=1e-9))[expected > 5].sum())
    assert chi2 < 52, "differs from the target model (chance of this by luck: about 1 in 1000)"
