#!/usr/bin/env python3
"""Check that a growing agent conversation keeps every rendered prompt a prefix of the next one.

The prompt cache resumes a turn only where the new prompt still matches a kept state token for token. An agent loop
sends the whole conversation again after each tool result, so every prompt must start with the previous one. This
script builds a synthetic loop the way agent clients send it (the engine's own tool call ids: call_0 in every reply),
renders each step with the server's /tokenize (template and tokenizer only: no GPU work, no cache state) and reports
the first token where a prompt stops matching the one before, plus the header the template gave each tool result
(/detokenize).

Usage: tools/prompt_prefix_check.py [--url http://127.0.0.1:8888] [--steps 6]
Exit status 0 when every step is a prefix of the next and every result is named after its own call.
"""
import argparse
import json
import re
import sys
import urllib.request

TOOLS = [
    {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": {"path": {"type": "string"}, "command": {"type": "string"}}}}}
    for name, desc in (("read", "Read a file"), ("edit", "Edit a file"), ("shell", "Run a shell command"))
]
CALLS = [("shell", {"command": "ls"}), ("read", {"path": "stats.py"}), ("edit", {"path": "stats.py"}),
         ("shell", {"command": "pytest -q"}), ("edit", {"path": "stats.py"}), ("shell", {"command": "pytest -q"}),
         ("read", {"path": "README.md"}), ("shell", {"command": "git diff"})]


def post(url, path, body):
    req = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8888")
    ap.add_argument("--steps", type=int, default=6)
    args = ap.parse_args()
    messages = [{"role": "system", "content": "You are a coding agent."},
                {"role": "user", "content": "Fix the failing test in stats.py."}]
    prompts, names = [], []
    for step in range(min(args.steps, len(CALLS))):
        name, arguments = CALLS[step]
        names.append(name)
        messages.append({"role": "assistant", "content": "", "reasoning_content": "Next: %s." % name,
                         "tool_calls": [{"id": "call_0", "type": "function",
                                         "function": {"name": name, "arguments": json.dumps(arguments)}}]})
        messages.append({"role": "tool", "tool_call_id": "call_0", "content": "result %d" % step})
        prompts.append(post(args.url, "/tokenize", {"messages": messages, "tools": TOOLS})["tokens"])
    ok = True
    for i in range(len(prompts) - 1):
        a, b = prompts[i], prompts[i + 1]
        diff = next((j for j in range(len(a)) if j >= len(b) or a[j] != b[j]), None)
        print("step %d (%d tokens) -> step %d (%d tokens): %s" % (
            i + 1, len(a), i + 2, len(b), "prefix" if diff is None else "DIFFERS at token %d" % diff))
        ok &= diff is None
    text = post(args.url, "/detokenize", {"tokens": prompts[-1]}).get("prompt", "")
    headers = re.findall(r"<\|message_tool\|>([^<]*)<", text)
    print("tool result headers: %s" % headers)
    print("calls they answer:   %s" % names)
    ok &= headers == names
    print("OK" if ok else "FAIL: prompts that stop matching re-read the conversation; see model/chat_template.jinja")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
