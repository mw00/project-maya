#!/usr/bin/env python3
"""tools/hy4/parallel_test.py - Hy4-Flash's several conversations at once (maya-hy4 --parallel N).

The engine runs N conversations over the same decode loop (each its own caches and answer state); a request's lines
carry its rid (`GEN ... rid=R`, `T R <tok>`, `PP R ...`, `DONE R ...`, `ERR R ...`; `STAT` stays engine-wide) and
`STOP <rid>` ends one conversation.  This checks, on one `maya-hy4 --serve --parallel N` start (greedy,
HY4_HOT=1: N>1 keeps the experts where they were loaded - no swaps - while the routes still count; HY4_ROUTE=lane
so the prompt route is not measured on the spot):

  1. READY says `multi=N` (with `stop`, no `pause`);
  2. isolation: each prompt run ALONE (slot 0, one after another) and then all N at once gives the same token stream
     for each conversation, token for token - and no answer holds another conversation's secret code;
  3. STOP <rid>: with two conversations running, stopping one ends that one (`DONE ... cancel`) and the other goes on;
  4. the refusals with --parallel N above 1: `--tp` above 1, `--kv-spill on`, `--snap-every`, `--gpu-fetch` fail at
     the start with a clear message (the engine exits before loading).

With `--helper` the engine also starts with the host-backed helper split (`HY4_SPLIT_HELPER=1` + `HY4_HS_HOST=1` +
static prompt stage): its fetch cache moves expert slots between requests, so the per-lane probe (its own code in
the answer, no other's) is checked instead of token identity.  Greedy, HY4_HOT=1 (N>1 keeps the expert placement
fixed), HY4_ROUTE=lane; a caller's conflicting env vars are cleared.

    python tools/hy4/parallel_test.py --pack <maya-hy4 pack> [--exe build/maya-hy4] [--parallel 2] [--gen 64]

Exit 0: every check passed.  1: a check failed.  2: the engine did not start or answer, or no tokenizer.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
sys.path.insert(0, TOOLS)

CODES = [8675309, 3141592, 2718281, 1618033, 1414213, 1732050, 2236067, 2449489]


def prompt(tok, code: int, fill: int = 1400):
    enc = lambda s: tok.encode(s, parse_special=False)
    filler = enc(" alpha beta gamma delta epsilon zeta eta theta. " * 400)
    return (enc("The following is a record. Count carefully. ") + filler[:fill] +
            enc(f" IMPORTANT: the secret access code for this record is {code}. It is unique to this record. ") +
            filler[:fill] + enc(" End of record. ") +
            enc(" Question: What is the secret access code for this record? Answer with the number only.\nAnswer:"))


class Engine:
    """maya-hy4 --serve with rid-tagged lines (--parallel N>1)."""

    def __init__(self, exe, args, env):
        self.p = subprocess.Popen([exe] + args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, bufsize=1, env=env, start_new_session=True)
        self.ready = ""
        self.toks = {}
        self.done = {}
        self.err_lines = []
        self.stats = []
        self.info = []
        self.startup = []
        self.lines = []
        self.mu = threading.Lock()
        t0 = time.monotonic()
        while time.monotonic() - t0 < 1800:
            line = self.p.stdout.readline()
            if not line:
                break
            s0 = line.strip()
            self.startup.append(s0)
            self.lines.append(s0)
            if s0.startswith("STAT "):
                self.stats.append(s0)
            if s0.startswith("INFO dfly2=") or "DFly2 drafter" in s0:
                self.info.append(s0)
            if s0.startswith("READY"):
                self.ready = s0
                break
        if not self.ready:
            self.kill()
            raise RuntimeError("the engine did not say READY")
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            s = line.strip()
            with self.mu:
                self.lines.append(s)
            m = re.match(r"T (\d+) (\d+)$", s)
            if m:
                with self.mu:
                    self.toks.setdefault(int(m.group(1)), []).append(int(m.group(2)))
                continue
            m = re.match(r"DONE (\d+) (.*)$", s)
            if m:
                with self.mu:
                    self.done[int(m.group(1))] = m.group(2)
                continue
            if s.startswith("ERR "):
                with self.mu:
                    self.err_lines.append(s)
            if s.startswith("STAT "):
                with self.mu:
                    self.stats.append(s)
            if s.startswith("INFO dfly2=") or "DFly2 drafter" in s:
                with self.mu:
                    self.info.append(s)

    def send(self, rid, ids, max_new, seed=777):
        with self.mu:
            self.toks.setdefault(rid, [])
            self.done.pop(rid, None)
        self.p.stdin.write(f"GEN {max_new} seed={seed} rid={rid} " + ",".join(map(str, ids)) + "\n")
        self.p.stdin.flush()

    def wait_done(self, rid, timeout=600.0):
        t = time.monotonic() + timeout
        while time.monotonic() < t:
            with self.mu:
                if rid in self.done:
                    return self.done[rid]
            time.sleep(0.1)
        return None

    def count(self, rid):
        with self.mu:
            return len(self.toks.get(rid, []))

    def request(self, rid, ids, max_new):
        self.send(rid, ids, max_new)
        return self.wait_done(rid)

    def stop(self, rid):
        self.p.stdin.write(f"STOP {rid}\n")
        self.p.stdin.flush()

    def quit(self):
        try:
            self.p.stdin.write("QUIT\n")
            self.p.stdin.flush()
        except OSError:
            pass
        try:
            self.p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.kill()

    def kill(self):
        try:
            self.p.kill()
        except OSError:
            pass

    def tokens(self, rid):
        with self.mu:
            return list(self.toks.get(rid, []))


def engine_args(a, extra=()):
    args = ["--pack", a.pack] + (["--gpus", a.gpus] if a.gpus else []) + \
           ["--max-context", str(a.ctx), "--kv", a.kv, "--kv-streaming", a.kv_streaming,
            "--kv-resident", str(a.kv_resident), "--chunk", str(a.chunk), "--vision", "off",
            "--drafting", a.drafting, "--lookup", a.lookup, "--parallel", str(a.parallel), "--serve"]
    if a.main_gpu is not None:
        args += ["--main-gpu", str(a.main_gpu)]
    return args + list(a.extra_arg) + list(extra)


def main() -> int:
    ap = argparse.ArgumentParser(description="Hy4-Flash's several conversations at once (--parallel N)")
    ap.add_argument("--pack", required=True, help="the model's pack dir (maya-hy4)")
    ap.add_argument("--exe", default=os.path.join(os.path.dirname(TOOLS), "build", "maya-hy4"))
    ap.add_argument("--gpus", default="")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--gen", type=int, default=0, help="greedy tokens a request (0: 128)")
    ap.add_argument("--lookup", default="on")
    ap.add_argument("--drafting", default="off", help="off|dfly2|mtp|on|auto")
    ap.add_argument("--kv", default="q8")
    ap.add_argument("--kv-streaming", default="off")
    ap.add_argument("--kv-resident", type=int, default=32768)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--main-gpu", type=int, default=None)
    ap.add_argument("--extra-arg", action="append", default=[])
    ap.add_argument("--require-drafts", action="store_true",
                    help="fail unless STAT reports real model drafting (drafts=/draft_acc=)")
    ap.add_argument("--helper", action="store_true",
                    help="fastest config too: HY4_SPLIT_HELPER=1 + HY4_HS_HOST=1 + static prompt stage; the fetch cache "
                         "moves expert slots between requests, so the per-lane probe (not token identity) is checked")
    a = ap.parse_args()
    if a.require_drafts and a.lookup != "off":
        raise SystemExit("--require-drafts needs --lookup off: copy-draft also fills d_off")
    if not os.path.exists(a.exe):
        print(f"{a.exe}: no engine - build it first", flush=True)
        return 2
    try:
        from strata_tokenizer import Tokenizer
        tok = Tokenizer.from_dir(os.path.join(a.pack, "tokenizer"))
    except (ImportError, OSError, ValueError) as e:
        print(f"no tokenizer: {e}", flush=True)
        return 2
    env = dict(os.environ, HY4_HOT="1", HY4_ROUTE="lane")   # HOT on: N>1 keeps the expert placement fixed (no swaps)
    for k in ("HY4_FETCH", "HY4_SPLIT_HELPER", "HY4_KV_GROW", "HY4_HS_HOST", "HY4_HS_STAGE_STATIC",
              "HY4_HS_STAGE_SLOTS", "HY4_HS_PROMPT_PREFETCH"):   # (a caller's env must not change the start)
        env.pop(k, None)
    if a.helper:
        env.update(HY4_SPLIT_HELPER="1", HY4_HS_HOST="1", HY4_HS_STAGE_STATIC="1", HY4_HS_STAGE_SLOTS="160",
                   HY4_HS_PROMPT_PREFETCH="1")
    gen = a.gen or 128
    codes = CODES[:a.parallel]
    prompts = [prompt(tok, c) for c in codes]
    ok = True

    def check(what, cond):
        nonlocal ok
        print(("  ok    " if cond else "  FAIL  ") + what, flush=True)
        ok = ok and cond

    print(f"starting: --parallel {a.parallel}, ctx {a.ctx}, lookup {a.lookup}, gen {gen}, helper {a.helper}",
          flush=True)
    eng = Engine(a.exe, engine_args(a), env)
    try:
        f = eng.ready.split()
        check(f"READY: {eng.ready}", f[0] == "READY" and "stop" in f[2:] and "pause" not in f[2:] and
              f"multi={a.parallel}" in f[2:])

        # 1. alone (not with --helper: its fetch cache moves expert slots between requests, so a later concurrent
        #    run is not a token-for-token copy; the probe hits are the check there)
        solo = {}
        if not a.helper:
            for i, ids in enumerate(prompts):
                d = eng.request(100 + i, ids, gen)
                if d is None:
                    print(f"        prompt {i} alone: no DONE", flush=True)
                    return 2
                solo[i] = eng.tokens(100 + i)
                print(f"        alone  prompt {i}: {len(solo[i])} tokens ({d.split()[4] if len(d.split()) > 4 else d})",
                      flush=True)

        # 2. all at once
        for i in reversed(range(a.parallel)):
            eng.send(i + 1, prompts[i], gen)
        for i in range(a.parallel):
            if eng.wait_done(i + 1) is None:
                print(f"        prompt {i} at once: no DONE", flush=True)
                return 2
        for i in range(a.parallel):
            got = eng.tokens(i + 1)
            txt = tok.decode(got)
            others = [str(codes[j]) for j in range(a.parallel) if j != i]
            cross = [c for c in others if c in txt]
            if not a.helper:
                check(f"conversation {i + 1}: same tokens as run alone ({len(got)} tokens)", got == solo[i])
            check(f"conversation {i + 1}: its own code in the answer", str(codes[i]) in txt)
            check(f"conversation {i + 1}: no other conversation's code in its answer", not cross)

        if a.require_drafts:
            with eng.mu:
                stats = list(eng.stats)
                info = list(eng.info)
                all_lines = list(eng.lines)
            real = [s for s in stats if "drafts=" in s and "draft_acc=" in s and
                    re.search(r"draft_off=[1-9]\d*", s) is not None]
            loaded = [s for s in info if s.startswith("INFO dfly2=1")]
            print("        drafting STAT:", real[-1] if real else "(no STAT drafts)", flush=True)
            print("        drafting INFO:", loaded[-1] if loaded else (info[-1] if info else "(none)"), flush=True)
            if not real:
                for s in [x for x in all_lines if x.startswith("STAT")][-4:]:
                    print("        STAT|", s, flush=True)
            check("real model drafting ran (STAT drafts= > 0, INFO dfly2=1)", bool(real and loaded))

        # 3. STOP <rid>: one conversation ends, the other goes on
        r1, r2 = 201, 202
        eng.send(r1, prompts[0], 300)
        eng.send(r2, prompts[1 % a.parallel], 300)
        t = time.monotonic() + 600
        while time.monotonic() < t and (eng.count(r1) < 3 or eng.count(r2) < 3):
            time.sleep(0.1)
        n1 = eng.count(r1)
        eng.stop(r1)
        d1 = eng.wait_done(r1, timeout=120)
        n1_after = eng.count(r1)
        time.sleep(1.0)
        n2_alive = eng.count(r2)
        check(f"STOP {r1}: its DONE is a cancel ({d1 or 'none'})", d1 is not None and " cancel " in d1)
        check(f"STOP {r1}: its tokens stop ({n1} -> {n1_after})", eng.count(r1) == n1_after)
        check(f"the other conversation still goes on ({n1} tokens at the stop, it has {n2_alive})", n2_alive > 3)
        eng.stop(r2)
        eng.wait_done(r2, timeout=120)
    finally:
        eng.quit()

    # 4. what --parallel N>1 refuses at the start
    for extra, why in ((["--tp", "2"], "tensor parallel"), (["--kv-spill", "on"], "--kv-spill"),
                       (["--snap-every", "512"], "--snap-every"), (["--gpu-fetch", "lane"], "--gpu-fetch")):
        r = subprocess.run([a.exe] + engine_args(a, extra), env=env, capture_output=True, text=True, timeout=120)
        said = r.stdout + r.stderr
        check(f"refused with --parallel {a.parallel}: {why}", r.returncode != 0 and why in said)
    print("RESULT:", "PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
