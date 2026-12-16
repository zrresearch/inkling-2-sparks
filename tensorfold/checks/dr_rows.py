#!/usr/bin/env python3
"""Drafted vs plain logprob rows (Codex on 0118): greedy chat replies with logprobs (top 5) and the prompt's
prompt_logprobs, once as served (drafts on: first-token + verify-window rows) and once with "draft": false (plain decode
rows); tokens, every row's chosen logprob and top-5 ids/logprobs must be equal, and the prompt rows too. Negative control:
the same prompt with one prompt token changed must give different prompt rows (the check can see a difference).
  dr_rows.py URL MODEL IDS_JSON [TOKENS=96]"""
import json, sys, urllib.request
url, model, idsf = sys.argv[1:4]; T = int(sys.argv[4]) if len(sys.argv) > 4 else 96
ids = json.load(open(idsf))["wiki0"]


def post(path, b):
    r = urllib.request.Request(url + path, json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=3600))


def chat(p, draft):
    b = {"model": model, "messages": [{"role": "user", "content": p}], "temperature": 0, "max_tokens": T, "logprobs": True,
         "top_logprobs": 5, "chat_template_kwargs": {"enable_thinking": False}}
    if not draft:
        b["draft"] = False
    c = post("/v1/chat/completions", b)
    ch = c["choices"][0]
    rows = [(x["token"], x["logprob"], tuple((y["token"], y["logprob"]) for y in x["top_logprobs"])) for x in ch["logprobs"]["content"]]
    acc = (c.get("speculative") or {}).get("accepted")
    return ch["message"].get("content") or "", rows, (c.get("tensorfold") or {}).get("drafts"), acc


def prompt_rows(toks, draft):
    b = {"model": model, "prompt": toks, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 5}
    if not draft:
        b["draft"] = False
    pl = post("/v1/completions", b)["choices"][0]["prompt_logprobs"]
    return [json.dumps(r, sort_keys=True) if r else None for r in pl]


bad = 0
for p in ["Explain in four sentences why the sky is blue.", "Write a Python function that returns the n-th Fibonacci number.",
          "List three causes of the French Revolution, one line each."]:
    a, ra, da, aa = chat(p, True); b, rb, db, ab = chat(p, False)
    same = a == b and ra == rb and len(ra) > 0  # Codex on 0122-0123: empty row arrays are not evidence
    bad += not same
    first = next((i for i, (x, y) in enumerate(zip(ra, rb)) if x != y), None)
    print(f"chat {p[:32]!r}: drafted({da}, accepted {aa}) vs plain({db}, accepted {ab}): {len(ra)} rows, {'SAME' if same else f'DIFFER at row {first}'}", flush=True)
    # Codex on 0118: the compared drafted reply itself must have accepted drafts (verify-window rows really used), the plain none
    # Codex on 0120-0121: the plain count must be reported and zero (an absent field is not evidence)
    # Codex on 0122-0123: counts must be real ints (JSON true/false are not), and the plain reply must report drafts off
    if da is not True or db is not False or type(aa) is not int or aa <= 0 or type(ab) is not int or ab != 0:
        print(f"  UNCHECKED: the compared drafted reply accepted no drafts, or the plain one did / did not report a count ({aa!r}, {ab!r})")
        bad += 1
for L in (2047, 3000):
    pa, pb = prompt_rows(ids[:L], True), prompt_rows(ids[:L], False)
    ok = pa == pb and len(pa) == L
    bad += not ok
    print(f"prompt rows {L}: drafted vs plain {'SAME' if ok else 'DIFFER'} ({len(pa)} rows)", flush=True)
# 0120: a grammar that excludes the unconstrained first token: the first row must score the chosen token (finite)
def structured(draft, grammar=True):
    b = {"model": model, "messages": [{"role": "user", "content": "What is the capital of France? Answer in one word."}], "temperature": 0,
         "max_tokens": 16, "logprobs": True, "top_logprobs": 0, "chat_template_kwargs": {"enable_thinking": False},
         "response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}}
    if not grammar:
        del b["response_format"]
    if not draft:
        b["draft"] = False
    ch = post("/v1/chat/completions", b)["choices"][0]
    return ch["message"].get("content") or "", [(x["token"], x["logprob"]) for x in ch["logprobs"]["content"]]
try:
    sa, rs = structured(True); sb, rp = structured(False)
    _, rf = structured(False, grammar=False)  # the unconstrained first pick, same prompt
    import math
    finite = all(math.isfinite(lp) for _, lp in rs) and all(math.isfinite(lp) for _, lp in rp)
    # Codex on 0120-0121: rows must exist, and the grammar must really have changed the first token
    excluded = bool(rs) and bool(rf) and rs[0][0] != rf[0][0]
    ok = finite and bool(rs) and excluded and sa == sb and rs == rp
    print(f"structured first token: first {rs[0] if rs else None} vs free pick {rf[0][0] if rf else None} (grammar changed it: {excluded}); "
          f"{len(rs)} rows; finite {finite}; drafted == plain {sa == sb and rs == rp}")
    bad += not ok
except Exception as ex:
    print(f"structured first token: FAIL ({ex})"); bad += 1
neg = list(ids[:2047]); neg[1000] = ids[1001] if ids[1001] != ids[1000] else ids[1002]
pn = prompt_rows(neg, True); pa = prompt_rows(ids[:2047], True)
seen = pn != pa
print(f"negative control (one prompt token changed): rows {'differ (seen)' if seen else 'EQUAL (check is blind)'}")
bad += not seen
print("DR-ROWS", "PASS" if not bad else f"FAIL ({bad})")
sys.exit(0 if not bad else 1)  # Codex on 0120-0121: a FAIL exits nonzero
