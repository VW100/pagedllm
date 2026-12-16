"""Serves the same requests with this engine and with Hugging Face static batching."""
import argparse
import time

import numpy as np
import torch
from common import fetch, save, workload
from transformers import AutoModelForCausalLM, AutoTokenizer

from pagedllm import Engine, Model, Request

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
p.add_argument("--requests", type=int, default=512)
p.add_argument("--out", default="results/throughput.json")
args = p.parse_args()

folder = fetch(args.model)
tok = AutoTokenizer.from_pretrained(folder)
jobs = workload(tok, args.requests)
wanted = sum(n for _, n in jobs)
print(f"{len(jobs)} requests, {sum(len(q) for q, _ in jobs)} prompt tokens, {wanted} output tokens", flush=True)
results = []


def report(name, seconds, latency, **extra):
    row = dict(name=name, seconds=seconds, tokens_per_second=wanted / seconds, median_latency=float(np.median(latency)),
               p95_latency=float(np.percentile(latency, 95)), **extra)
    results.append(row)
    print({k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()}, flush=True)


def run_engine(max_batch, kernel="cuda", graphs=True, blocks=4096):
    model = Model.load(folder, kernel=kernel)
    engine = Engine(model, blocks, max_batch=max_batch, graphs=graphs)
    engine.run([Request(q, n) for q, n in workload(tok, 256, seed=1)])  # warm-up, which also records the graphs
    engine.stats = dict.fromkeys(engine.stats, 0)
    requests, used, held = [Request(q, n) for q, n in jobs], [], []
    torch.cuda.synchronize()
    start = time.perf_counter()
    for r in requests:
        engine.submit(r)
    while engine.waiting or engine.running:
        engine.step()
        if engine.running:
            used.append(sum(r.length for r in engine.running))
            held.append(len({b for r in engine.running for b in r.blocks}) * engine.block_size)
    seconds = time.perf_counter() - start
    assert all(len(r.output) == n for r, (_, n) in zip(requests, jobs))
    name = "engine" if graphs else "engine without graphs" if kernel == "cuda" else "engine without graphs or kernel"
    report(name, seconds, [r.finished - start for r in requests], max_batch=max_batch,
           tokens_per_cache_slot=float(np.sum(used) / np.sum(held)), **engine.stats)
    del engine, model
    torch.cuda.empty_cache()


def run_static(batch):
    """Fixed batches in arrival order. Each batch runs until its longest answer is done."""
    model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
    tok.padding_side = "left"
    model.generation_config.update(temperature=None, top_p=None, top_k=None, do_sample=False, repetition_penalty=1.0)
    latency = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    for i in range(0, len(jobs), batch):
        part = jobs[i:i + batch]
        longest = max(n for _, n in part)
        x = tok.pad({"input_ids": [q for q, _ in part]}, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            model.generate(**x, max_new_tokens=longest, min_new_tokens=longest, pad_token_id=tok.pad_token_id)
        torch.cuda.synchronize()
        latency += [time.perf_counter() - start] * len(part)
    report("Hugging Face, static batches", time.perf_counter() - start, latency, max_batch=batch)
    del model
    torch.cuda.empty_cache()


for size in (32, 64, 128):
    run_engine(size)
run_engine(128, graphs=False)
run_engine(128, kernel="copy", graphs=False)
for size in (32, 64):
    run_static(size)
save(args.out, dict(model=args.model, requests=len(jobs), output_tokens=wanted, rows=results))
