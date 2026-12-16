#!/usr/bin/env python3
"""Phase 0 baseline: greedy coherence + token sha, 1x/4x decode tok/s (T=0 and T=0.7), cold prefill tok/s + TTFT.

usage: bench_phase0.py [--url http://127.0.0.1:8888] [--reps 3] [--sizes 2048,8192,32768] [--tokens 256]
Uses the server's own timings (tensorfold.tokens_per_second, prefill_seconds, time_to_first_token). Every prefill
prompt starts with a fresh random nonce so nothing past the chat template's opening can come from the prompt cache.
"""
import argparse
import json
import random
import statistics
import threading
import time
import urllib.request

MODEL = "Inkling-2-Small-Derisked-NVFP4"
WORDS = ("river stone lantern harbor meadow copper signal winter orchard engine valley thread mirror canyon "
         "ledger beacon garden circuit marble falcon prairie compass glacier tunnel violet anchor summit").split()


def post(url, body, timeout=3600):
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def chat(url, prompt, max_tokens, temperature, seed=None):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": temperature}
    if seed is not None:
        body["seed"] = seed
    return post(url, body)


def prose(n_words, rng):
    out = []
    while len(out) < n_words:
        k = rng.randint(6, 14)
        s = [rng.choice(WORDS) for _ in range(k)]
        s[0] = s[0].capitalize()
        out.extend(s[:-1] + [s[-1] + "."])
    return " ".join(out[:n_words])


def decode(url, prompt, streams, tokens, temperature):
    out = [None] * streams

    def one(i):
        out[i] = chat(url, prompt, tokens, temperature, seed=1234 + i if temperature else None)

    ts = [threading.Thread(target=one, args=(i,)) for i in range(streams)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    per = [r["tensorfold"]["tokens_per_second"] for r in out]
    toks = [r["usage"]["completion_tokens"] for r in out]
    return sum(per), statistics.mean(per), toks


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8888")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--sizes", default="2048,8192,32768")
    p.add_argument("--skip-decode", action="store_true")
    p.add_argument("--skip-prefill", action="store_true")
    a = p.parse_args()
    url = a.url.rstrip("/").removesuffix("/v1")

    r = chat(url, "What is 17 + 25? Answer in one sentence.", 256, 0)
    m = r["choices"][0]["message"]
    print(f"coherence: content={m.get('content')!r}")
    print(f"coherence: reasoning={m.get('reasoning_content')!r}")
    print(f"coherence: token_sha={r['tensorfold'].get('token_sha')} completion_tokens={r['usage']['completion_tokens']}"
          f" finish={r['choices'][0]['finish_reason']}", flush=True)

    if not a.skip_decode:
        prompt = "Explain why the sky is blue in a few paragraphs."
        decode(url, prompt, 1, 16, 0)  # warm up
        for temp in (0.0, 0.7):
            for s in (1, 4):
                rs = [decode(url, prompt, s, a.tokens, temp) for _ in range(a.reps)]
                tot = statistics.median(x[0] for x in rs)
                each = statistics.median(x[1] for x in rs)
                print(f"decode T={temp} {s}x: {tot:6.2f} tok/s total, {each:6.2f} per stream "
                      f"(median of {a.reps}; tokens {rs[0][2]}; totals {[round(x[0], 2) for x in rs]})", flush=True)

    if not a.skip_prefill:
        rng = random.Random(time.time_ns())
        for target in map(int, a.sizes.split(",")):
            words = int(target * 0.78)  # calibrated below per run
            rows = []
            for k in range(a.reps):
                for _ in range(4):  # adjust word count toward the target token count
                    nonce = f"[session {rng.getrandbits(64):016x}] "
                    text = nonce + prose(words, rng) + "\n\nSummarize the text above in one sentence."
                    r = chat(url, text, 1, 0)
                    pt = r["usage"]["prompt_tokens"]
                    if abs(pt - target) <= target * 0.03:
                        break
                    words = int(words * target / pt)
                tf = r["tensorfold"]
                cached = r["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
                rows.append((pt, cached, tf["prefill_seconds"], tf["time_to_first_token"]))
            for pt, cached, ps, ttft in rows:
                print(f"  run {pt} tok cached={cached} prefill={ps:.3f}s ttft={ttft:.3f}s -> {(pt - cached) / ps:.0f} tok/s")
            med = sorted(rows, key=lambda x: x[2])[len(rows) // 2]
            print(f"prefill ~{target}: {med[0]} tok ({med[1]} cached) {(med[0] - med[1]) / med[2]:7.0f} tok/s "
                  f"TTFT {med[3]:.3f} s (median of {a.reps})", flush=True)


if __name__ == "__main__":
    main()
