"""Compares greedy answers with Hugging Face on the real model in half precision.

Rounding differs between the two, so a few answers may part ways at near-ties. The first token
where they differ, and the gap between the two best choices there, show whether that is the cause.
"""
import argparse

import torch
from common import fetch, save, workload
from transformers import AutoModelForCausalLM, AutoTokenizer

from pagedllm import Engine, Model, Request

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
p.add_argument("--prompts", type=int, default=48)
p.add_argument("--tokens", type=int, default=96)
p.add_argument("--out", default="results/agreement.json")
args = p.parse_args()

folder = fetch(args.model)
tok = AutoTokenizer.from_pretrained(folder)
prompts = [q for q, _ in workload(tok, args.prompts, seed=1)]
mine = [r.output for r in Engine(Model.load(folder), 4096).run([Request(q, args.tokens) for q in prompts])]
hf = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
same, gaps = 0, []
for q, m in zip(prompts, mine):
    with torch.inference_mode():  # one pass over my answer gives HF's choice after every prefix
        logits = hf(torch.tensor([q + m], device="cuda")).logits[0, len(q) - 1:-1].float()
    differs = torch.nonzero(logits.argmax(-1).cpu() != torch.tensor(m))[:, 0].tolist()
    same += not differs
    gaps += [float(logits[i].max() - logits[i, m[i]]) for i in differs]
total = sum(map(len, mine))
print(f"{same} of {len(prompts)} answers identical; {len(gaps)} of {total} tokens differ; "
      f"largest logit gap {max(gaps, default=0):.3f}", flush=True)
save(args.out, dict(model=args.model, answers=len(prompts), identical=same, tokens=total, differing=len(gaps),
                    largest_gap=max(gaps, default=0.0)))
