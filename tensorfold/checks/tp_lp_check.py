#!/usr/bin/env python3
"""TP check of prompt_logprobs at chunk boundaries: for L in LENS, the row that scores token L (row L-1, the last row of a
prompt pass when L is a multiple of 2048) from prompt_logprobs=5 on ids[:L+1], against the first-token row of ids[:L]
(logprobs=5 on the generated token: the sampler's bf16 gather on rank 0, a separate path). Pass: the pick's logprob is
finite with a rank >= 1, the top-1 token is the same, >= 4 of the top-5 agree, matching logprobs within 0.15 (the bf16 path rounds logits).
  tp_lp_check.py URL MODEL IDS.json [LENS=2048,4096,2047,3000]"""
import json, math, sys, urllib.request
url, model, path = sys.argv[1:4]; lens = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "2048,4096,2047,3000").split(",")]
ids = json.load(open(path))["wiki0"]; K = 5  # the completions logprobs cap (OpenAI: 5)
def post(b):
    r = urllib.request.Request(f"{url}/v1/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=3600))
ok = True
for L in lens:
    a = post({"model": model, "prompt": ids[:L], "max_tokens": 1, "temperature": 0, "logprobs": K})["choices"][0]["logprobs"]["top_logprobs"][0]
    pl = post({"model": model, "prompt": ids[:L + 1], "max_tokens": 1, "temperature": 0, "prompt_logprobs": K})["choices"][0]["prompt_logprobs"]
    row = pl[L]; pick = row[str(ids[L])]
    b = {v["decoded_token"]: v["logprob"] for k, v in row.items() if v["rank"] <= K}
    top_a = max(a, key=a.get); top_b = min(row.values(), key=lambda v: v["rank"])["decoded_token"]
    common = set(a) & set(b); d = max((abs(a[t] - b[t]) for t in common), default=float("inf"))
    good = math.isfinite(pick["logprob"]) and pick["rank"] >= 1 and top_a == top_b and len(common) >= K - 1 and d <= 0.15
    ok &= good
    print(f"L={L}: pick {ids[L]} logprob {pick['logprob']:.4f} rank {pick['rank']}; top-1 {top_a!r} vs {top_b!r}; "
          f"top-{K} common {len(common)}; max |d| {d:.4f} -> {'OK' if good else 'BAD'}", flush=True)
print("TP-LP", "PASS" if ok else "FAIL")
