"""Speed and acceptance rate of speculative decoding for different kinds of text."""
import argparse
import gzip
import json
import time
import urllib.request

import torch
from common import chat, dolly, fetch, save
from transformers import AutoTokenizer

from pagedllm import Model
from pagedllm.speculative import autoregressive, speculative

p = argparse.ArgumentParser()
p.add_argument("--target", default="Qwen/Qwen2.5-3B-Instruct")
p.add_argument("--draft", default="Qwen/Qwen2.5-0.5B-Instruct")
p.add_argument("--prompts", type=int, default=12)
p.add_argument("--tokens", type=int, default=160)
p.add_argument("--out", default="results/speculative.json")
args = p.parse_args()

target_dir, draft_dir = fetch(args.target), fetch(args.draft)
tok = AutoTokenizer.from_pretrained(target_dir)
target, draft = Model.load(target_dir), Model.load(draft_dir)


def get(url):
    return urllib.request.urlopen(url).read()


human_eval = [json.loads(x) for x in gzip.decompress(get(
    "https://github.com/openai/human-eval/raw/master/data/HumanEval.jsonl.gz")).decode().splitlines()]
gsm = [json.loads(x) for x in get("https://raw.githubusercontent.com/openai/grade-school-math/master/"
                                  "grade_school_math/data/test.jsonl").decode().splitlines()]
writing = [r for r in dolly() if r["category"] in ("creative_writing", "brainstorming", "open_qa")]
tasks = {"code": ["Complete this Python function.\n" + r["prompt"] for r in human_eval],
         "maths": [r["question"] for r in gsm], "writing": [r["instruction"] for r in writing]}

rows = []
for heat in (0.0, 1.0):
    for name, texts in tasks.items():
        prompts = [chat(tok, t) for t in texts[:args.prompts]]
        autoregressive(target, prompts[0], 16)
        def measure(run):
            gen, count = torch.Generator("cuda").manual_seed(0), 0
            totals = dict(proposed=0, accepted=0, passes=0)
            torch.cuda.synchronize()
            start = time.perf_counter()
            for q in prompts:
                out, stats = run(q, gen)
                count += len(out)
                for k in totals:
                    totals[k] += stats.get(k, 0)
            return count / (time.perf_counter() - start), totals
        base, _ = measure(lambda q, g: (autoregressive(target, q, args.tokens, heat, generator=g), {}))
        for guesses in (1, 2, 3, 4, 6, 8):
            speed, t = measure(lambda q, g: speculative(target, draft, q, args.tokens, guesses, heat, generator=g))
            rows.append(dict(task=name, temperature=heat, guesses=guesses, baseline=base, tokens_per_second=speed,
                             speedup=speed / base, acceptance=t["accepted"] / t["proposed"]))
            print({k: round(v, 3) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
save(args.out, dict(target=args.target, draft=args.draft, tokens=args.tokens, prompts=args.prompts, rows=rows))
