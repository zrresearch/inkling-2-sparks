#!/usr/bin/env python3
"""nll.py for TensorFold: prompt log-likelihood of a fixed text through /v1/completions with prompt_logprobs=1, saved in
nll.py's format ([logprob of the actual token, top-1 token id] per position) so `nll.py compare` reads it.
  nll_tf.py probe "short text" [--url URL] [--model M]        raw reply (to check the format first)
  nll_tf.py save OUT.json TEXT.txt [--url URL] [--model M] [--chunks 4]
Accepts vLLM-style prompt_logprobs (a list per position of {token_id: {logprob, rank}}, the prompt token first).
"""
import json, math, sys, urllib.request

def arg(n, d):
    return sys.argv[sys.argv.index(n) + 1] if n in sys.argv else d

URL = arg("--url", "http://127.0.0.1:8893"); MODEL = arg("--model", "Inkling-2-Small-mul1-TP4")

def post(body):
    req = urllib.request.Request(f"{URL}/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=7200) as r:
        return json.load(r)

def req(prompt):
    return post({"model": MODEL, "prompt": prompt, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 1})

def parse(j, ids_needed=True):
    pl = j["choices"][0]["prompt_logprobs"]
    rec = []
    for pos in pl[1:]:
        if isinstance(pos, dict):
            items = list(pos.items())
            actual = items[0]
            top = min(items, key=lambda kv: kv[1].get("rank", 1 << 30))
            rec.append((float(actual[1]["logprob"]), int(top[0])))
        else:
            raise SystemExit(f"unexpected prompt_logprobs entry: {json.dumps(pos)[:300]}")
    return rec, len(pl)

if sys.argv[1] == "probe":
    j = req(sys.argv[2]); print(json.dumps(j)[:3000])
    rec, n = parse(j); print(f"parsed {len(rec)} positions of {n}:", rec)
else:
    out, path = sys.argv[2], sys.argv[3]; ch = int(arg("--chunks", "4"))
    text = open(path).read(); n = len(text) // ch; rec = []
    for c in range(ch):
        r, m = parse(req(text[c * n:(c + 1) * n])); rec += r
        print(f"chunk {c}: {m - 1} positions", flush=True)
    json.dump(rec, open(out, "w"))
    print(f"{len(rec)} positions, perplexity {math.exp(-sum(r[0] for r in rec) / len(rec)):.4f}")
