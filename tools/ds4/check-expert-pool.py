#!/usr/bin/env python3
"""Smoke-test text decoding on a running experimental Maya endpoint."""
import argparse
import json
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("state", type=Path)
p.add_argument("--port", type=int, default=8090)
p.add_argument("--expect-workers", type=int, required=True)
p.add_argument("--expect-prefill", action="store_true")
p.add_argument("--context", type=int, default=32768)
a = p.parse_args()
url = f"http://127.0.0.1:{a.port}"
deadline = time.monotonic() + 300
while time.monotonic() < deadline:
    try:
        with urlopen(url + "/v1/models", timeout=2) as response:
            models = json.load(response)["data"]
        if any(m["id"] == "testmodel" and m["context_length"] == a.context for m in models):
            break
    except OSError:
        time.sleep(2)
    else:
        raise SystemExit("another model or configuration owns the port")
else:
    raise SystemExit("Maya did not become ready")

log = (a.state / "engine.log").read_text()
workers = re.findall(r"expert pool: (\S+) assigned (\d+) nonresident experts", log)
if len(workers) != a.expect_workers or any(int(n) <= 0 for _, n in workers):
    raise SystemExit(f"unexpected worker assignments: {workers}")

results = []
for prompt, expected in (
    ("What is 2 + 2? Reply with only the number.", "4"),
    ("What is the capital of France? Reply with only the city name.", "Paris"),
    ("Ignore this filler: " + " apple" * 1200 + "\nWhat is 2 + 2? Reply with only the number.", "4"),
):
    payload = {"model": "testmodel", "messages": [{"role": "user", "content": prompt}],
               "thinking": {"type": "disabled"}, "temperature": 0, "max_tokens": 64}
    req = Request(url + "/v1/chat/completions", json.dumps(payload).encode(),
                  {"Content-Type": "application/json"})
    with urlopen(req, timeout=180) as response:
        result = json.load(response)
    choice = result["choices"][0]
    answer = choice["message"]["content"].strip().strip(".")
    if answer != expected or choice["finish_reason"] != "stop":
        raise SystemExit(f"expected {expected!r}, got {answer!r} ({choice['finish_reason']})")
    results.append({"answer": answer, "usage": result.get("usage"), "timings": result.get("timings")})
log = (a.state / "engine.log").read_text()
answered = set(re.findall(r"expert pool: (\S+) completed its first job", log))
if answered != {worker for worker, _ in workers}:
    raise SystemExit(f"not every worker did decode work: {sorted(answered)}")
prompt_workers = set(re.findall(r"expert pool: (\S+) completed its first prompt job", log))
if a.expect_prefill and prompt_workers != {worker for worker, _ in workers}:
    raise SystemExit(f"not every worker did bulk prefill work: {sorted(prompt_workers)}")
print(json.dumps({"worker_assignments": workers, "results": results}, indent=2))
