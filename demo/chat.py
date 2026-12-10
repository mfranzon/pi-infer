#!/usr/bin/env python3
"""Minimal streaming chat client for pim-serve (OpenAI-style API)."""
import json, sys, time, urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://192.168.2.11:9990/v1/chat/completions"
DIM, BOLD, CYAN, GREEN, RESET = "\033[2m", "\033[1m", "\033[36m", "\033[32m", "\033[0m"

def stream(messages):
    body = {"messages": messages, "stream": True, "enable_thinking": False, "max_tokens": 400, "temperature": 0.7}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    start, first, tokens, text = time.time(), None, 0, ""
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            delta = json.loads(line[6:])["choices"][0]["delta"].get("content", "")
            if not delta:
                continue
            if first is None:
                first = time.time()
            tokens += 1
            text += delta
            print(delta, end="", flush=True)
    end = time.time()
    rate = (tokens - 1) / (end - first) if first and tokens > 1 else 0
    print(f"\n{DIM}[{tokens} tokens, {rate:.1f} tok/s, first token after {first - start:.1f} s]{RESET}\n")
    return text

messages = []
while True:
    try:
        user = input(f"{BOLD}{CYAN}you>{RESET} ")
    except EOFError:
        break
    if user.strip() in ("/quit", "/exit"):
        break
    if not user.strip():
        continue
    messages.append({"role": "user", "content": user})
    print(f"{BOLD}{GREEN}qwen4>{RESET} ", end="", flush=True)
    messages.append({"role": "assistant", "content": stream(messages)})
