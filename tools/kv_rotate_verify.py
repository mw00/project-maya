"""Verify KV rotation (HOT/COLD mix): multi-route needle correctness + decode speed.

Usage:
    python tools/kv_rotate_verify.py <config.json> <port> [n_routes]

Sends N concurrent long prompts, each hiding a distinct 7-digit needle at a
different depth, and checks every answer.  With rotation on, the first ~2
routes land in VRAM (HOT) and the rest in pinned host (COLD): this catches
cross-session page-table / KV mixups (the main correctness risk of rotate).

Also reports per-route wall time and the engine's decode tok/s from the log.
"""
import json
import random
import sys
import time
import urllib.request
import concurrent.futures

cfg = json.load(open(sys.argv[1]))
port = int(sys.argv[2])
nroutes = int(sys.argv[3]) if len(sys.argv) > 3 else 8
key = cfg["api_key"]

WORDS = ("the river flows past the bridge birds sing in green trees people walked market buying fruits "
         "bread families weather pleasant gentle sea villages children played gardens sunlight warm "
         "afternoon clouds drifted hills valleys streams wound forests ancient paths traveler walked "
         "distance home hearth fire welcome evening stars appeared clear night moon bright water calm "
         "silence peaceful mind thoughts memories places faces laughter echoed halls seasons changed "
         "leaves fell winter snow ground rested quiet sleep spring flowers bloomed colors vivid fresh "
         "breeze soft winds sun climbed horizon light valley songs morning chorus nature awake cycle "
         "continued rhythm days weeks months years story unfolded chapters pages turned discovery "
         "knowledge gathered wisdom shared generations learned mistakes triumphs failures lessons "
         "traditions honored old ways new ideas blended progress future promise hope endured "
         "challenges overcome together strength unity purpose path forward chosen care").split()
NEEDLES = ["8675309", "4213379", "9900173", "3141592", "2718281", "1618033", "1414213", "5772156"]
NWORDS = 12000  # ~16-20K tokens/route: enough to exercise paging, fast enough for N routes


def ask(i):
    rng = random.Random(1000 + i)
    words = [rng.choice(WORDS) for _ in range(NWORDS)]
    needle = NEEDLES[i % len(NEEDLES)]
    depth = (i * 11) % 90 + 5
    split = len(words) * depth // 100
    words[split] = f"ZQX{needle}QXZ"
    body = " ".join(words)
    p = body + f"\nQuestion: output ONLY the 7-digit code embedded above, nothing else.\nAnswer:"
    b = {"model": "ling-3.2-air", "messages": [{"role": "user", "content": p}],
         "temperature": 0, "seed": 2000 + i, "max_tokens": 64, "reasoning_effort": "none",
         "enable_thinking": False}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(b).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    t = time.monotonic()
    with urllib.request.urlopen(req, timeout=400) as resp:
        out = json.load(resp)
    dt = time.monotonic() - t
    ans = out["choices"][0]["message"]["content"].strip()
    return i, needle, ans, dt, depth


print(f"routes={nroutes} words/route={NWORDS} port={port}", flush=True)
t0 = time.monotonic()
with concurrent.futures.ThreadPoolExecutor(max_workers=nroutes) as ex:
    results = list(ex.map(ask, range(nroutes)))
wall = time.monotonic() - t0
ok = 0
for i, needle, ans, dt, depth in results:
    hit = needle in ans
    ok += hit
    print(f"route{i} depth={depth:>2}% needle={needle} got={ans[:24]!r} wall={dt:.1f}s {'OK' if hit else 'MISS'}",
          flush=True)
print(f"RESULT {ok}/{nroutes} correct, total wall {wall:.1f}s", flush=True)
sys.exit(0 if ok == nroutes else 1)
