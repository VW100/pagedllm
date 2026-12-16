"""Measures the effect of sharing a long system prompt between requests."""
import argparse
import time

import numpy as np
import torch
from common import chat, dolly, fetch, save
from transformers import AutoTokenizer

from pagedllm import Engine, Model, Request

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
p.add_argument("--requests", type=int, default=128)
p.add_argument("--out", default="results/prefix.json")
args = p.parse_args()

folder = fetch(args.model)
tok, model = AutoTokenizer.from_pretrained(folder), Model.load(folder)
rows = dolly()


def make(notes, questions):
    system = "You answer customer questions. Use these notes.\n" + "\n".join(r["response"] for r in notes)
    system = tok.decode(tok(system)["input_ids"][:1500])
    return [chat(tok, r["instruction"], system) for r in questions]


prompts = make(rows[:40], rows[100:100 + args.requests])
warm_up = make(rows[40:80], rows[500:500 + args.requests])
out = []
for share in (False, True):
    engine = Engine(model, 4096, max_batch=64, share_prefixes=share)
    engine.run([Request(q, 32) for q in warm_up])  # also records the graphs
    engine.stats = dict.fromkeys(engine.stats, 0)
    torch.cuda.synchronize()
    start = time.perf_counter()
    done = engine.run([Request(q, 32) for q in prompts])
    out.append(dict(shared=share, seconds=time.perf_counter() - start, prompt_tokens=sum(map(len, prompts)),
                    reused_tokens=engine.stats["reused_tokens"], peak_batch=engine.stats["peak_batch"],
                    preemptions=engine.stats["preemptions"],
                    mean_time_to_first_token=float(np.mean([r.first_token - start for r in done]))))
    print(out[-1], flush=True)
save(args.out, dict(model=args.model, requests=len(prompts), rows=out))
