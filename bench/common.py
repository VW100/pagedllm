import json
import random
import urllib.request
from pathlib import Path

import torch

DOLLY = "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl"


def fetch(name: str) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(name, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])


def dolly(folder="data"):
    path = Path(folder) / "dolly.jsonl"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(DOLLY, path)
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def chat(tokenizer, text, system=None):
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": text}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def workload(tokenizer, count, seed=0):
    """Real questions, with the length of the human-written answer as the amount to generate."""
    rows = dolly()
    random.Random(seed).shuffle(rows)
    out = []
    for r in rows:
        prompt = chat(tokenizer, (r["instruction"] + "\n" + r["context"]).strip())
        length = len(tokenizer(r["response"])["input_ids"])
        if len(prompt) <= 1024:
            out.append((prompt, min(max(length, 8), 512)))
        if len(out) == count:
            return out


def save(path, data):
    data["device"] = torch.cuda.get_device_name()
    Path(path).parent.mkdir(exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=1))
    print("saved", path, flush=True)
