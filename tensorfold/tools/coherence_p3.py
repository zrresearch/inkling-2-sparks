#!/usr/bin/env python3
"""Phase 3 opt-in coherence: greedy arithmetic and coding prompts, printing the answers and token shas.

usage: coherence_p3.py [--url http://127.0.0.1:8888] [--tokens 1024]
Run on the exact config and on TF_INKLING2_ATTN_FP8=1 / TF_INKLING2_PREFILL_TC=1 (a restart each) and compare.
The long-prompt case is over 32 rows, so with TF_INKLING2_PREFILL_TC=1 its prompt experts take the FP4 mma.
"""
import argparse
import json
import urllib.request

MODEL = "Inkling-2-Small-Derisked-NVFP4"
CODE = '''def merge(intervals):
    intervals.sort()
    out = []
    for s, e in intervals:
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out
'''
CASES = [
    ("arith", "What is 17 + 25? Answer in one sentence.", 256),
    ("arith2", "Compute 123 * 47. Show the result only.", 512),
    ("code-write", "Write a Python function is_prime(n) that returns True if n is prime. Only the code.", None),
    ("code-read", "Here is a function:\n\n" + CODE * 6 + "\nWhat does merge([[1,3],[2,6],[8,10]]) return? "
     "Answer with the list only.", 512),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8888")
    p.add_argument("--tokens", type=int, default=1024)
    a = p.parse_args()
    for name, text, mt in CASES:
        body = {"model": MODEL, "messages": [{"role": "user", "content": text}], "max_tokens": mt or a.tokens,
                "temperature": 0}
        req = urllib.request.Request(a.url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=3600) as r:
            out = json.load(r)
        m, u = out["choices"][0]["message"], out["usage"]
        print(f"== {name}: prompt={u['prompt_tokens']} completion={u['completion_tokens']} "
              f"finish={out['choices'][0]['finish_reason']} token_sha={out['tensorfold'].get('token_sha')}")
        print(f"   content: {m.get('content')!r}")
        print(f"   reasoning[:300]: {(m.get('reasoning_content') or '')[:300]!r}", flush=True)


if __name__ == "__main__":
    main()
