#!/usr/bin/env python3
"""Phase 2 parity probe: fixed greedy prompts whose prompt calls take the ordered exchange (>= 32 rows), token shas.

usage: parity_p2.py [--url http://127.0.0.1:8888] [--tokens 64] > shas.txt
Run once with TF_INKLING2_ORDERED_EXCHANGE=1 and once with =0 (a restart each), then diff the outputs.
The prompts are deterministic (seeded prose), so the same text reaches both servers; lengths cross the 32-row
threshold and the 2,048-row prompt-chunk boundary (uneven tails included).
"""
import argparse
import json
import random
import urllib.request

MODEL = "Inkling-2-Small-Derisked-NVFP4"
WORDS = ("river stone lantern harbor meadow copper signal winter orchard engine valley thread mirror canyon "
         "ledger beacon garden circuit marble falcon prairie compass glacier tunnel violet anchor summit").split()


def prose(n_words, seed):
    rng, out = random.Random(seed), []
    while len(out) < n_words:
        s = [rng.choice(WORDS) for _ in range(rng.randint(6, 14))]
        s[0] = s[0].capitalize()
        out.extend(s[:-1] + [s[-1] + "."])
    return " ".join(out[:n_words])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8888")
    p.add_argument("--tokens", type=int, default=64)
    a = p.parse_args()
    cases = [("sha-prompt", "What is 17 + 25? Answer in one sentence.", 256)]
    for words in (25, 230, 1650, 1700, 4700):
        cases.append((f"prose{words}", prose(words, words) + "\n\nSummarize the text above in one sentence.", a.tokens))
    for name, text, mt in cases:
        body = {"model": MODEL, "messages": [{"role": "user", "content": text}], "max_tokens": mt, "temperature": 0}
        req = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=3600) as r:
            out = json.load(r)
        u = out["usage"]
        print(f"{name}: prompt={u['prompt_tokens']} cached={u.get('prompt_tokens_details', {}).get('cached_tokens', 0)}"
              f" completion={u['completion_tokens']} token_sha={out['tensorfold'].get('token_sha')}", flush=True)


if __name__ == "__main__":
    main()
