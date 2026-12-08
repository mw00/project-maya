#!/usr/bin/env python3
"""GPU E2E for the RAM-holder ledger, KV-dir lock and restart prefix hits.

Starts the engine directly on an isolated GPU config with a fresh empty KV
directory, verifies that a second engine is rejected by engine.lock, checks
in-process RAM prefix reuse, optionally fills RAM to force a cold spill, then
kills -9 and restarts to verify the disk catalog hit and the reported stats.

Usage: python3 tools/verify_holder_ledger_e2e.py <config.json>
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import strata_tokenizer as ST

CFG = json.load(open(sys.argv[1]))
TOK = ST.Tokenizer.from_dir(CFG["tokenizer"])
TARGET = int(CFG["target_tokens"])
SEG_TOK = int(CFG.get("seg_tok", 1024))
MIN_HIT = TARGET - SEG_TOK
MODE = CFG["mode"]
KV_DIR = Path(CFG["kv_dir"]).resolve()
# Do not inherit host KV pointers: MAYA_LING_PAGING_DIR can override --restore-dir.
ENV = {k: v for k, v in os.environ.items() if not k.startswith("MAYA_LING_")}
ENV.update(CFG.get("env", {}))


def guard_paths():
    work = Path(CFG["cwd"]).resolve() / "data"
    prod = Path("/mnt/data_ssd/LLM/project-maya-ling-3.2-air-kv-cache").resolve()
    if work.resolve() not in KV_DIR.parents:
        raise RuntimeError(f"kv_dir outside test data root: {KV_DIR}")
    if KV_DIR == prod or prod in KV_DIR.parents:
        raise RuntimeError(f"refusing to use production KV root: {KV_DIR}")
    log = Path(CFG["log"]).resolve()
    if log.parent != work.resolve():
        raise RuntimeError(f"log outside test data root: {log}")

FILLER = ("The weather in the town was pleasant and the rivers flowed gently toward the sea. "
          "Many people walked through the market buying fruits and bread for their families. ")
NEEDLE = "REMINDER: the magic code you must remember is 8675309. "
QUESTION1 = "\nQuestion: what is two plus two? Answer:"
QUESTION2 = "\nQuestion: what is the magic code? Answer with the 7-digit number only.\nAnswer:"
PAD_IDS = TOK.encode(" " + FILLER)


def aligned_prefix(marker=""):
    """Exactly TARGET tokens, needle near the front, question at the end."""
    q = TOK.encode(QUESTION1)
    body = TOK.encode(marker + NEEDLE + FILLER * 400)
    if len(body) > TARGET - len(q):
        body = body[: TARGET - len(q)]
    while len(body) < TARGET - len(q):
        body.extend(PAD_IDS[: TARGET - len(q) - len(body)])
    assert len(body) == TARGET - len(q)
    return body + q


def start():
    f = open(CFG["log"], "ab")
    p = subprocess.Popen([CFG["exe"]] + CFG["args"], cwd=CFG["cwd"], env=ENV,
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=f,
                         text=True, bufsize=1)
    t0 = time.time()
    while time.time() - t0 < 300:
        line = p.stdout.readline()
        if not line:
            break
        if line.startswith("READY"):
            print("[engine] ready", line.strip(), flush=True)
            return p, f
    p.kill(); p.wait(timeout=10); f.close()
    raise RuntimeError("engine did not become ready")


def gen(p, rid, ids, max_new=12):
    p.stdin.write(f"GEN {max_new} temperature=0 rid={rid} {','.join(map(str, ids))}\n")
    p.stdin.flush()
    pp = None
    done = None
    toks = []
    lines = []
    t0 = time.time()
    while time.time() - t0 < 900:
        line = p.stdout.readline()
        if not line:
            break
        lines.append(line)
        if line.startswith("PP "):
            v = line.split()
            if len(v) >= 7 and int(v[1]) == rid:
                pp = {"reused": int(v[6]), "prompt": int(v[2])}
        elif line.startswith("T "):
            v = line.split()
            if len(v) >= 3 and int(v[1]) == rid:
                toks.append(int(v[2]))
        elif line.startswith("DONE "):
            v = line.split()
            if len(v) >= 2 and int(v[1]) == rid:
                done = {"reused": int(v[9]) if len(v) > 9 else None,
                        "hits": int(v[10]) if len(v) > 10 else None,
                        "lookups": int(v[11]) if len(v) > 11 else None,
                        "why": v[6] if len(v) > 6 else "",
                        "fields": len(v)}
                break
    if done is None:
        raise RuntimeError(f"timeout waiting for rid={rid}")
    return pp, done, TOK.decode(toks), lines


def kill(p, f):
    p.kill()
    p.wait(timeout=15)
    f.close()


def stderr_text():
    try:
        return Path(CFG["log"]).read_text(errors="replace")
    except FileNotFoundError:
        return ""


def main():
    guard_paths()
    if KV_DIR.exists():
        import shutil
        shutil.rmtree(KV_DIR)
    Path(CFG["log"]).write_text("")
    print(f"[setup] mode={MODE} kv_dir={KV_DIR} target={TARGET}", flush=True)

    p, f = start()
    all_stdout = []
    try:
        # 1) strict KV-directory exclusivity
        second = subprocess.run([CFG["exe"]] + CFG["args"], cwd=CFG["cwd"], env=ENV,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, timeout=180)
        lock_ok = second.returncode == 2 and "already used by another engine" in second.stderr
        print("[lock]", "PASS" if lock_ok else "FAIL",
              f"rc={second.returncode} {second.stderr.strip().splitlines()[-1:] }", flush=True)

        # 2) cold first request + in-process RAM/disk prefix hit
        prefix = aligned_prefix()
        pp1, done1, ans1, lines1 = gen(p, 1, prefix)
        all_stdout += lines1
        print("[turn1]", json.dumps({"pp": pp1, "done": done1, "answer": ans1[:60]},
                                    ensure_ascii=False), flush=True)
        suffix = TOK.encode(QUESTION2)
        pp2, done2, ans2, lines2 = gen(p, 2, prefix + TOK.encode(ans1.strip()) + suffix, max_new=24)
        all_stdout += lines2
        ram_hit = bool(pp2 and pp2["reused"] >= MIN_HIT and done2["reused"] == pp2["reused"])
        print("[turn2]", json.dumps({"pp": pp2, "done": done2, "answer": ans2[:80]},
                                    ensure_ascii=False), flush=True)

        # Restart checks the most recently spilled prefix.  Helpers differ from
        # the original at token 0, so their later checkpoints are the ones that
        # survive in the small startup catalog window.
        restart_ids = prefix + TOK.encode(ans1.strip()) + suffix
        # 3) for non-paging, force RAM cap pressure so cold blocks spill to disk
        if MODE == "nonpaging":
            for i in range(int(CFG.get("helpers", 0))):
                hp = aligned_prefix(f"Variant {i}. ")
                _, hd, ha, hl = gen(p, 10 + i, hp, max_new=2)
                all_stdout += hl
                restart_ids = hp + TOK.encode(ha.strip()) + suffix
                print(f"[helper {i}]", json.dumps({"reused": hd["reused"]}), flush=True)
    finally:
        kill(p, f)

    # 4) SIGKILL then restart: RAM is empty, any hit must come from disk
    p, f = start()
    try:
        pp3, done3, ans3, lines3 = gen(p, 100, restart_ids, max_new=24)
        all_stdout += lines3
        disk_hit = bool(pp3 and pp3["reused"] >= MIN_HIT and done3["reused"] == pp3["reused"])
        needle_ok = "8675309" in ans3
        print("[restart]", json.dumps({"pp": pp3, "done": done3, "answer": ans3[:80],
                                       "needle": needle_ok}, ensure_ascii=False), flush=True)
    finally:
        kill(p, f)

    log = stderr_text()
    bad = [s for s in ("missing block", "stale disk_id", "block load failed",
                       "CoW exhausted", "out of memory") if s in log]
    stdout_bad = [line.strip() for line in all_stdout if line.startswith("ERR ")]
    stats_ok = all(d is not None and d["hits"] is not None and d["lookups"] is not None
                   for d in (done1, done2, done3))
    ok = lock_ok and ram_hit and disk_hit and needle_ok and stats_ok and not bad and not stdout_bad
    print("[summary]", json.dumps({"lock": lock_ok, "ram_hit": ram_hit, "disk_hit": disk_hit,
                                   "needle": needle_ok, "stats": stats_ok,
                                   "bad_log": bad, "err_lines": stdout_bad},
                                  ensure_ascii=False), flush=True)
    print("[RESULT]", "PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
