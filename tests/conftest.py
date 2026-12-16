import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from pagedllm.model import Model


def make_pair(tmp_path, seed=0, vocab=97, hidden=64, layers=2):
    """A tiny random model in Hugging Face format, loaded by both implementations."""
    torch.manual_seed(seed)
    config = Qwen2Config(vocab_size=vocab, hidden_size=hidden, intermediate_size=96, num_hidden_layers=layers,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                         tie_word_embeddings=seed % 2 == 0, initializer_range=0.2)
    hf = Qwen2ForCausalLM(config).eval()
    folder = tmp_path / f"model{seed}"
    hf.save_pretrained(folder)
    return hf, Model.load(folder, device="cpu", dtype=torch.float32)


@pytest.fixture
def pair(tmp_path):
    return make_pair(tmp_path)


def greedy_reference(hf, prompt, count):
    """Recomputes the whole sequence for every token: slow, but with nothing to get wrong."""
    ids = list(prompt)
    with torch.no_grad():
        for _ in range(count):
            ids.append(int(hf(torch.tensor([ids])).logits[0, -1].argmax()))
    return ids[len(prompt):]
