#!/usr/bin/env python3
"""Panel V5 S2: repeat-heavy greedy decode (output that copies the prompt), for TF_INKLING2_COPY_DRAFTS A/Bs.
Prints each case's median tokens/s (server's tensorfold block) and a sha of the content, so runs can be compared
for identical output. usage: copy_bench.py [--reps 5] [--url http://127.0.0.1:8888]"""
import argparse, hashlib, json, statistics, urllib.request

CODE = '''import json
from dataclasses import dataclass, field


@dataclass
class Account:
    name: str
    balance: float = 0.0
    history: list = field(default_factory=list)

    def deposit(self, amount):
        if amount <= 0:
            raise ValueError("deposit must be positive")
        self.balance += amount
        self.history.append(("deposit", amount))

    def withdraw(self, amount):
        if amount <= 0:
            raise ValueError("withdrawal must be positive")
        if amount > self.balance:
            raise ValueError("insufficient funds")
        self.balance -= amount
        self.history.append(("withdraw", amount))

    def to_json(self):
        return json.dumps({"name": self.name, "balance": self.balance, "history": self.history})


def load(path):
    with open(path) as f:
        data = json.load(f)
    accounts = []
    for item in data:
        account = Account(item["name"], item.get("balance", 0.0))
        for kind, amount in item.get("history", []):
            account.history.append((kind, amount))
        accounts.append(account)
    return accounts


def total(accounts):
    return sum(account.balance for account in accounts)
'''
CASES = {
    "rename": "Rewrite this Python module exactly, changing only the class name Account to Wallet everywhere. "
              "Output only the code.\n\n" + CODE,
    "docstrings": "Reproduce this Python module unchanged, except add a one-line docstring to each function and "
                  "method. Output only the code.\n\n" + CODE,
}


def run(url, model, prompt, max_tokens):
    b = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
         "temperature": 0, "chat_template_kwargs": {"reasoning_effort": "none"}}
    r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(b).encode(),
                                                                {"Content-Type": "application/json"}), timeout=900))
    return r["tensorfold"]["tokens_per_second"], r["usage"]["completion_tokens"], r["choices"][0]["message"]["content"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8888")
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--max-tokens", type=int, default=700)
    a = p.parse_args()
    model = json.load(urllib.request.urlopen(a.url + "/v1/models"))["data"][0]["id"]
    for name, prompt in CASES.items():
        run(a.url, model, prompt, 16)  # warm the prompt cache path once
        rs = [run(a.url, model, prompt, a.max_tokens) for _ in range(a.reps)]
        shas = sorted({hashlib.sha256(c.encode()).hexdigest()[:12] for _, _, c in rs})
        print(f"copy {name}: {statistics.median(t for t, _, _ in rs):.2f} tok/s (median of {a.reps}; runs "
              f"{[round(t, 2) for t, _, _ in rs]}; tokens {rs[0][1]}; sha {','.join(shas)})")


if __name__ == "__main__":
    main()
