#!/usr/bin/env python3
"""Greedy replies alone vs next to structured-output requests (Codex sign-off reviews of 0120-0125; 0122/0124/0126).

A verify batch with a grammar-masked window used to draw every row from bf16 rows, so an unmasked greedy neighbor could
pick differently than alone on a near tie. For each prompt: its greedy reply alone (drafts as served, logprobs top 5),
then the same request started together with a long structured (json_schema) request so both streams share verify
rounds. The plain reply must equal its solo reply in token ids (tensorfold.token_sha256), text and complete logprob row
objects; the structured reply must equal its own solo reply in token ids and text. Every reply must be nonempty, report
a token sha, and (plain) return rows. Whether rounds were shared is not visible in a reply: boot with
TF_INKLING2_VERIFY_TRACE=1 and count rank 0's 'streams=2' lines (gate-0127.sh does).
The window that crosses a grammar's activation (0124) is not reachable over HTTP (schema grammars start active; Codex on
0124-0125): its selection is covered by the engine's unit tests, not here.
  mixed_grammar.py URL MODEL [TOKENS=400] [REPS=2]
Exit 0 only on MIXED-GRAMMAR PASS."""
import hashlib, json, sys, threading, urllib.request

url, model = sys.argv[1:3]
T = int(sys.argv[3]) if len(sys.argv) > 3 else 400
REPS = int(sys.argv[4]) if len(sys.argv) > 4 else 2
PROMPTS = ["Explain in detail how a bicycle's gears work, for a curious twelve-year-old.",
           "Write a short story about a lighthouse keeper who finds a message in a bottle.",
           "Compare the economic causes of the First and Second World Wars in several paragraphs.",
           "Describe step by step how to bake sourdough bread at home, including the starter."]
SCHEMA = {"type": "object", "properties": {"countries": {"type": "array", "items": {"type": "object", "properties": {
    "name": {"type": "string"}, "capital": {"type": "string"}, "population_millions": {"type": "number"},
    "fact": {"type": "string"}}, "required": ["name", "capital", "population_millions", "fact"]}}}, "required": ["countries"]}
SPROMPT = "List 25 countries of the world with their capitals, populations in millions and one interesting fact each, as JSON."


def post(b):
    """(text, rows as canonical JSON, token_sha256) of a reply."""
    r = urllib.request.Request(url + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    c = json.load(urllib.request.urlopen(r, timeout=3600))
    m = c["choices"][0]
    rows = [json.dumps(x, sort_keys=True) for x in ((m.get("logprobs") or {}).get("content") or [])]
    return m["message"].get("content") or "", rows, (c.get("tensorfold") or {}).get("token_sha256")


def plain(p):
    return post({"model": model, "messages": [{"role": "user", "content": p}], "temperature": 0, "max_tokens": T,
                 "logprobs": True, "top_logprobs": 5, "chat_template_kwargs": {"enable_thinking": False}})


def structured():
    return post({"model": model, "messages": [{"role": "user", "content": SPROMPT}], "temperature": 0, "max_tokens": T + 200,
                 "chat_template_kwargs": {"enable_thinking": False},
                 "response_format": {"type": "json_schema", "json_schema": {"name": "c", "schema": SCHEMA}}})


h = lambda s: hashlib.sha256(s.encode()).hexdigest()[:12]
bad = 0
s_text, _, s_sha = structured()
print(f"structured solo: {h(s_text)} ({len(s_text)} chars, tokens {str(s_sha)[:12]})", flush=True)
if not s_text or not s_sha:
    bad += 1
for p in PROMPTS:
    solo = plain(p)
    if not solo[0] or not solo[1] or not solo[2]:
        print(f"{p[:36]!r}: solo reply incomplete (text {bool(solo[0])}, rows {len(solo[1])}, sha {solo[2]!r})")
        bad += 1
        continue
    for rep in range(REPS):
        out = {}
        ts = threading.Thread(target=lambda: out.__setitem__("s", structured()))
        ts.start()
        got = plain(p)
        ts.join()
        same_p = got == solo
        same_s = out["s"][0] == s_text and out["s"][2] == s_sha
        first = next((i for i, (a, b) in enumerate(zip(got[0], solo[0])) if a != b), min(len(got[0]), len(solo[0])))
        print(f"{p[:36]!r} rep {rep}: plain next to structured {'SAME' if same_p else f'DIFFER (text at char {first}, rows equal {got[1] == solo[1]}, tokens equal {got[2] == solo[2]})'} "
              f"(tokens {str(got[2])[:12]}, {len(got[1])} rows); structured {'SAME' if same_s else 'DIFFER'}", flush=True)
        bad += (not same_p) + (not same_s)
print("MIXED-GRAMMAR", "PASS" if not bad else f"FAIL ({bad})")
sys.exit(0 if not bad else 1)
