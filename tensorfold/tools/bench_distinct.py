#!/usr/bin/env python3
"""4x decode with 4 different prompts vs one shared prompt: separates expert-routing diversity from sampler cost.

usage: bench_distinct.py [--url http://127.0.0.1:8888] [--reps 3] [--tokens 256]
Identical greedy streams route every row to the same experts; distinct prompts (or sampling) do not.
"""
import argparse
import statistics
import threading

from bench_phase0 import chat

PROMPTS = ["Explain why the sky is blue in a few paragraphs.",
           "Describe how a steam locomotive works in a few paragraphs.",
           "Write a few paragraphs about the history of the printing press.",
           "Explain how vaccines train the immune system, in a few paragraphs."]


def run(url, prompts, tokens, temperature):
    out = [None] * len(prompts)

    def one(i):
        out[i] = chat(url, prompts[i], tokens, temperature, seed=1234 + i if temperature else None)

    ts = [threading.Thread(target=one, args=(i,)) for i in range(len(prompts))]
    [t.start() for t in ts]
    [t.join() for t in ts]
    return sum(r["tensorfold"]["tokens_per_second"] for r in out), [r["usage"]["completion_tokens"] for r in out]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8888")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--tokens", type=int, default=256)
    a = p.parse_args()
    for name, prompts, temp in (("same prompt T=0", [PROMPTS[0]] * 4, 0.0), ("distinct prompts T=0", PROMPTS, 0.0),
                                ("distinct prompts T=0.7", PROMPTS, 0.7)):
        rs = [run(a.url, prompts, a.tokens, temp) for _ in range(a.reps)]
        print(f"4x {name}: {statistics.median(x[0] for x in rs):6.2f} tok/s total (median of {a.reps}; "
              f"tokens {rs[0][1]}; totals {[round(x[0], 2) for x in rs]})", flush=True)


if __name__ == "__main__":
    main()
