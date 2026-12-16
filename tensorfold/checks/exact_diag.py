#!/usr/bin/env python3
"""Greedy determinism diagnostics against a TensorFold server (thinking off, temperature 0, seed 0, 160 tokens).
  A serial repeats: each of P prompts sent alone R times.
  B identical concurrent: one prompt sent K times at once, compared with its serial reply.
  C distinct concurrent: all P prompts at once, compared with their serial replies; repeated R times.
Prints per-case reply sha (12 hex) and token sha; exit 0 if all equal, 1 if any differ.
  exact_diag.py [--url http://127.0.0.1:8893] [--model M] [--reps 3] [--k 4]"""
import argparse, hashlib, json, threading, urllib.request
P = ["Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
     "Explain in four sentences why the sky looks blue during the day and red at sunset.",
     "Translate into French: 'The old bridge was repaired before the winter storms came to the valley.'",
     "A train leaves at 09:40 and arrives at 13:15. How long is the trip? Show the steps."]
ap = argparse.ArgumentParser(); ap.add_argument("--url", default="http://127.0.0.1:8893"); ap.add_argument("--model", default="Inkling-2-Small-mul1-TP4")
ap.add_argument("--reps", type=int, default=3); ap.add_argument("--k", type=int, default=4); a = ap.parse_args()
def ask(p):
    b = {"model": a.model, "messages": [{"role": "user", "content": p}], "max_tokens": 160, "temperature": 0, "seed": 0,
         "chat_template_kwargs": {"reasoning_effort": "none"}}
    r = json.load(urllib.request.urlopen(urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=900))
    c = r["choices"][0]["message"].get("content") or ""
    return hashlib.sha256(c.encode()).hexdigest()[:12] + "/" + (r.get("tensorfold", {}).get("token_sha") or "")[:12] + f"/cached{r['usage'].get('prompt_tokens_details', {}).get('cached_tokens', 0)}"
def conc(ps):
    out = [None] * len(ps)
    def one(i): out[i] = ask(ps[i])
    ts = [threading.Thread(target=one, args=(i,)) for i in range(len(ps))]; [t.start() for t in ts]; [t.join() for t in ts]
    return out
key = lambda s: s.split("/cached")[0]
bad = 0
ref = {}
print("A serial repeats")
for i, p in enumerate(P):
    rs = [ask(p) for _ in range(a.reps)]; ref[i] = key(rs[0]); same = len({key(r) for r in rs}) == 1; bad += not same
    print(f"  p{i}: {'SAME' if same else 'DIFFER'} {rs}", flush=True)
print(f"B identical x{a.k} concurrent")
for i, p in enumerate(P[:2]):
    rs = conc([p] * a.k); same = all(key(r) == ref[i] for r in rs); bad += not same
    print(f"  p{i}: {'SAME as serial' if same else 'DIFFER'} {rs}", flush=True)
print("C distinct concurrent")
for r in range(a.reps):
    rs = conc(P); d = [i for i in range(len(P)) if key(rs[i]) != ref[i]]; bad += bool(d)
    print(f"  rep {r}: {'SAME as serial' if not d else 'DIFFER at ' + str(d)} {rs}", flush=True)
print("EXACT-DIAG", "PASS" if not bad else f"FAIL ({bad} cases differ)")
raise SystemExit(1 if bad else 0)
