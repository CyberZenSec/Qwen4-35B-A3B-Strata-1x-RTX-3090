#!/usr/bin/env python3
"""Smoke & concurrency benchmark (c=1, c=4, c=6 + 8K strict JSON) against a live Strata server."""
import argparse
import concurrent.futures
import json
import time
import urllib.request

PROMPTS = [
    "Write a Python implementation of a Red-Black tree with insert and search.",
    "Write a Python implementation of a lock-free ring buffer with unit tests.",
    "Write a Python implementation of Dijkstra shortest path with binary heap.",
    "Write a Python implementation of an HTTP/1.1 chunked transfer parser.",
    "Write a Python implementation of a B+ tree index with range queries.",
    "Write a Python implementation of a consistent hashing ring with virtual nodes.",
]


def call_chat(url, model, prompt, max_tokens=256, response_format=None):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    if response_format:
        body["response_format"] = response_format
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as resp:
        d = json.loads(resp.read().decode())
    dt = time.perf_counter() - t0
    return d["usage"]["completion_tokens"], dt, d["choices"][0]["message"].get("content", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18038")
    ap.add_argument("--model", default="qwen4-35b-a3b-ud-iq4_xs")
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()

    with urllib.request.urlopen(f"{args.url.rstrip('/')}/health", timeout=10) as resp:
        print("HEALTH:", resp.read().decode().strip())

    # Solo warmup + measured c=1
    for i in range(2):
        ct, dt, _ = call_chat(args.url, args.model, PROMPTS[0], args.max_tokens)
        print(f"c=1 run {i+1}: {ct} tok in {dt:.2f}s -> {ct/dt:.1f} tok/s")

    # Concurrent c=4 and c=6
    for conc in (4, 6):
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
            res = list(ex.map(lambda p: call_chat(args.url, args.model, p, args.max_tokens), PROMPTS[:conc]))
        wall = time.perf_counter() - t0
        tot = sum(r[0] for r in res)
        print(f"c={conc}: {tot} tok in {wall:.2f}s -> {tot/wall:.1f} tok/s agg ({tot/wall/conc:.1f}/stream)")


if __name__ == "__main__":
    main()
