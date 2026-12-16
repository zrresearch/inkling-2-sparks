#!/usr/bin/env python3
"""Small speed check for a TensorFold server (adapted from Mia's tools/bench_phase0.py: same request, same server timings
tensorfold.tokens_per_second / prefill_seconds / time_to_first_token, nonce'd cold prefill).
Decode: prose / code / count prompts at 1 and 4 concurrent streams, greedy (T=0), --tokens each, median of --reps;
total = sum of the per-stream speeds. Prefill: ~8K and ~32K-token fresh prose (nonce first), 1 output token.
  mul1_bench.py [--url http://127.0.0.1:8893] [--model M] [--reps 3] [--tokens 256] [--sizes 8192,32768]"""
import argparse, json, random, statistics, threading, time, urllib.request
WORDS = ("river stone lantern harbor meadow copper signal winter orchard engine valley thread mirror canyon "
         "ledger beacon garden circuit marble falcon prairie compass glacier tunnel violet anchor summit").split()
PROMPTS = {"prose": "Explain why the sky is blue in a few paragraphs.",
           "code": "Write a Python module that parses a CSV file of orders (id, customer, amount, date) and prints the total per customer per month, with type hints, docstrings and a main() entry point.",
           "count": "Count from 1 to 300, one number per line, no other text."}
a = None

def post(body, timeout=3600):
    req = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)

def chat(prompt, max_tokens, think=False):  # DRAFTS as the server serves them
    b = {"model": a.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": 0}
    if not think:
        b["chat_template_kwargs"] = {"reasoning_effort": "none"}
    return post(b)

def decode(prompt, streams):
    out = [None] * streams
    def one(i): out[i] = chat(prompt, a.tokens)
    ts = [threading.Thread(target=one, args=(i,)) for i in range(streams)]
    [t.start() for t in ts]; [t.join() for t in ts]
    per = [r["tensorfold"]["tokens_per_second"] for r in out]
    return sum(per), statistics.mean(per), [r["usage"]["completion_tokens"] for r in out]

def prose(n, rng):
    out = []
    while len(out) < n:
        s = [rng.choice(WORDS) for _ in range(rng.randint(6, 14))]; s[0] = s[0].capitalize(); out += s[:-1] + [s[-1] + "."]
    return " ".join(out[:n])

def main():
    global a
    p = argparse.ArgumentParser(); p.add_argument("--url", default="http://127.0.0.1:8893")
    p.add_argument("--model", default="Inkling-2-Small-mul1-TP4"); p.add_argument("--reps", type=int, default=3)
    p.add_argument("--tokens", type=int, default=256); p.add_argument("--sizes", default="8192,32768"); p.add_argument("--streams", default="1,4")
    a = p.parse_args(); a.url = a.url.rstrip("/")
    decode(PROMPTS["prose"], 1)  # warm up
    for name, prompt in PROMPTS.items():
        for s in map(int, a.streams.split(",")):
            rs = [decode(prompt, s) for _ in range(a.reps)]
            print(f"decode {name} {s}x: {statistics.median(x[0] for x in rs):6.2f} tok/s total, "
                  f"{statistics.median(x[1] for x in rs):6.2f} per stream (median of {a.reps}; tokens {rs[0][2]}; "
                  f"totals {[round(x[0], 2) for x in rs]})", flush=True)
    rng = random.Random(time.time_ns())
    for target in map(int, a.sizes.split(",")):
        words, rows = int(target * 0.78), []
        for _ in range(a.reps):
            for _ in range(4):
                text = f"[session {rng.getrandbits(64):016x}] " + prose(words, rng) + "\n\nSummarize the text above in one sentence."
                r = chat(text, 1); pt = r["usage"]["prompt_tokens"]
                if abs(pt - target) <= target * 0.03: break
                words = int(words * target / pt)
            tf = r["tensorfold"]; cached = r["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
            rows.append((pt, cached, tf["prefill_seconds"], tf["time_to_first_token"]))
        med = sorted(rows, key=lambda x: x[2])[len(rows) // 2]
        print(f"prefill ~{target}: {med[0]} tok ({med[1]} cached) {(med[0] - med[1]) / med[2]:7.0f} tok/s TTFT {med[3]:.3f} s "
              f"(median of {a.reps}; runs {[(x[0], round(x[2], 2)) for x in rows]})", flush=True)

if __name__ == "__main__":
    main()
