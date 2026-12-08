#!/usr/bin/env python3
"""GPU E2E for KV prefix-tree hit / update / rotation / eviction behavior.

The script drives the engine directly on isolated KV directories and parses
opt-in MAYA_LING_DBG_CACHE logs.  It never touches the production port or KV
root.  Phases use separate log files so a SIGKILL restart cannot mix rounds.

Usage: python3 tools/verify_kv_prefix_tree_e2e.py <config.json>
"""
import json
import os
import re
import shutil
import sqlite3
import struct
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import strata_tokenizer as ST

CFG = json.load(open(sys.argv[1]))
TOK = ST.Tokenizer.from_dir(CFG["tokenizer"])
TARGET = int(CFG["target_tokens"])
SEG_TOK = int(CFG["seg_tok"])
MIN_HIT = TARGET - SEG_TOK
MODE = CFG["mode"]
KEEP = int(CFG.get("keep_limit", 0))
MAX_NEW = int(CFG.get("max_new", 512))
HELPERS = int(CFG.get("helpers", 0))
KV_DIR = Path(CFG["kv_dir"]).resolve()
LOG_BASE = Path(CFG["log"]).resolve()

# Never inherit host KV pointers; they can override --restore-dir.
ENV = {k: v for k, v in os.environ.items() if not k.startswith("MAYA_LING_")}
ENV.update(CFG.get("env", {}))

FILLER = ("The weather in the town was pleasant and the rivers flowed gently toward the sea. "
          "Many people walked through the market buying fruits and bread for their families. ")
NEEDLE = "REMINDER: the magic code you must remember is 8675309. "
QUESTION1 = "\nQuestion: what is two plus two? Answer:"
QUESTION2 = "\nQuestion: what is the magic code? Answer with the 7-digit number only.\nAnswer:"
QUESTION_LONG = "\nContinue the story with many more sentences, in detail:\n"
PAD_IDS = TOK.encode(" " + FILLER)

RE_TOUCH = re.compile(r"ling dbg ram: touch slot=(-?\d+) n=(\d+) used_old=(\d+) used_new=(\d+) kind=([\w-]+)")
RE_DROP = re.compile(r"ling dbg ram: drop slot=(-?\d+) n=(\d+) kind=([\w-]+) used=(\d+) refs=(\d+) reason=(\w+)")
RE_SNAP = re.compile(r"ling ram: snap slot=(-?\d+) n=(\d+) mla=(\d)")
RE_PAGED_SNAP = re.compile(r"ling ram: paged snap slot=(-?\d+) n=(-?\d+) refs=(\d+)/(\d+)")
RE_RESTORED = re.compile(r"ling ram: restored slot=(-?\d+) reused=(\d+) \((zero-copy|mla-copy)\)")
RE_PAGED_RESTORE = re.compile(r"ling ram: paged restore slot=(-?\d+) reused=(\d+)")
RE_KV_TOUCH = re.compile(r"ling dbg kv: touch n=(\d+) touched=(\d+)")
RE_CATALOG = re.compile(r"ling dbg kv: catalog loaded=(\d+) top_tokens=(\d+)")


def guard_paths():
    work = Path(CFG["cwd"]).resolve() / "data"
    prod = Path("/mnt/data_ssd/LLM/project-maya-ling-3.2-air-kv-cache").resolve()
    if work.resolve() not in KV_DIR.parents:
        raise RuntimeError(f"kv_dir outside test data root: {KV_DIR}")
    if KV_DIR == prod or prod in KV_DIR.parents:
        raise RuntimeError(f"refusing to use production KV root: {KV_DIR}")
    if LOG_BASE.parent != work.resolve():
        raise RuntimeError(f"log outside test data root: {LOG_BASE}")


def aligned_prefix(marker=""):
    q = TOK.encode(QUESTION1)
    body = TOK.encode(marker + NEEDLE + FILLER * 200)
    if len(body) > TARGET - len(q):
        body = body[: TARGET - len(q)]
    while len(body) < TARGET - len(q):
        body.extend(PAD_IDS[: TARGET - len(q) - len(body)])
    assert len(body) == TARGET - len(q)
    return body + q


def long_prefix(marker=""):
    """A non-EOS-prone prompt so decode actually produces KDA-only snapshots."""
    q = TOK.encode(QUESTION_LONG)
    body = TOK.encode(marker + FILLER * 200)
    if len(body) > TARGET - len(q):
        body = body[: TARGET - len(q)]
    while len(body) < TARGET - len(q):
        body.extend(PAD_IDS[: TARGET - len(q) - len(body)])
    assert len(body) == TARGET - len(q)
    return body + q


def log_path(phase):
    return LOG_BASE.with_name(f"{LOG_BASE.stem}.{phase}.log")


def phase_text(phase):
    try:
        return log_path(phase).read_text(errors="replace")
    except FileNotFoundError:
        return ""


def start(phase, env_overrides=None):
    lp = log_path(phase)
    lp.write_text("")
    f = open(lp, "ab")
    env = ENV.copy()
    if env_overrides:
        env.update(env_overrides)
    p = subprocess.Popen([CFG["exe"]] + CFG["args"], cwd=CFG["cwd"], env=env,
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=f,
                         text=True, bufsize=1)
    t0 = time.time()
    while time.time() - t0 < 300:
        line = p.stdout.readline()
        if not line:
            break
        if line.startswith("READY"):
            print(f"[engine:{phase}] ready", line.strip(), flush=True)
            return p, f
    p.kill(); p.wait(timeout=10); f.close()
    raise RuntimeError(f"engine did not become ready: {phase}")


def gen(p, rid, ids, max_new):
    p.stdin.write(f"GEN {max_new} temperature=0 rid={rid} {','.join(map(str, ids))}\n")
    p.stdin.flush()
    pp = None
    done = None
    toks = []
    t0 = time.time()
    while time.time() - t0 < 900:
        line = p.stdout.readline()
        if not line:
            break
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
                        "lookups": int(v[11]) if len(v) > 11 else None}
                break
    if done is None:
        raise RuntimeError(f"timeout waiting for rid={rid}")
    return pp, done, TOK.decode(toks)


def kill(p, f):
    p.kill(); p.wait(timeout=15); f.close()


def db_snapshot():
    """rid -> (token list, last_used) from the isolated index.db."""
    db = KV_DIR / "index.db"
    if not db.exists():
        return {}
    con = sqlite3.connect(str(db))
    try:
        rows = con.execute("SELECT rid, n_tokens, last_used, tokens FROM kv_ckpt").fetchall()
    finally:
        con.close()
    out = {}
    for rid, n, lu, blob in rows:
        n = int(n or 0)
        toks = list(struct.unpack(f"<{n}i", blob)) if blob and n else []
        out[rid] = (toks, int(lu or 0))
    return out


def max_ckpt_tokens():
    db = KV_DIR / "index.db"
    if not db.exists():
        return 0
    con = sqlite3.connect(str(db))
    try:
        row = con.execute("SELECT MAX(n_tokens) FROM kv_ckpt").fetchone()
        return int(row[0] or 0)
    finally:
        con.close()


def main():
    guard_paths()
    if KV_DIR.exists():
        shutil.rmtree(KV_DIR)
    KV_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[setup] mode={MODE} kv_dir={KV_DIR} target={TARGET} keep={KEEP}", flush=True)

    prefix = aligned_prefix()
    checks = {}

    # 1) cold + in-process RAM hit in the SAME process; a fresh process would
    #    only hit disk and would not exercise the RAM LRU-touch hook.
    p, f = start("mem")
    try:
        pp1, d1, ans1 = gen(p, 1, prefix, MAX_NEW)
        hit_ids = prefix + TOK.encode(ans1.strip()) + TOK.encode(QUESTION2)
        pp2, d2, ans2 = gen(p, 2, hit_ids, 24)
    finally:
        kill(p, f)
    mem_log = phase_text("mem")
    touches = RE_TOUCH.findall(mem_log)
    restored = RE_RESTORED.findall(mem_log)
    checks["ram_hit"] = bool(pp2 and pp2["reused"] >= MIN_HIT and d2["reused"] == pp2["reused"])
    checks["lru_touch"] = any(int(t[3]) > int(t[2]) for t in touches)
    checks["touch_only_on_hit"] = len(touches) == 1
    # Paging imports through paging_import_prefix and emits paged restore, not
    # the zero-copy/mla-copy line used by the contiguous path.
    paged_restore = RE_PAGED_RESTORE.findall(mem_log)
    checks["restored_kind"] = bool(restored) if MODE != "paging" else bool(paged_restore)
    print("[hit]", json.dumps({"pp": pp2, "done": d2, "touches": len(touches),
                               "restored": len(restored)}, ensure_ascii=False), flush=True)

    # 2) KEEP / rotation / cap pressure.  Recreate a RAM hit in this process so
    #    the LRU touch can be checked against the later victim drops.
    p, f = start("pressure")
    try:
        _, _, _ = gen(p, 5, prefix, MAX_NEW)
        # Reuse the exact prompt: the prompt-end RAM snapshot ties the disk
        # checkpoint and wins by the >= rule, exercising the LRU touch hook.
        _, _, _ = gen(p, 6, prefix, 24)
        for i in range(HELPERS):
            hp = long_prefix(f"Variant {i}. ")
            _, hd, ha = gen(p, 10 + i, hp, MAX_NEW)
    finally:
        kill(p, f)
    pressure = phase_text("pressure")
    snaps = RE_SNAP.findall(pressure)
    drops = RE_DROP.findall(pressure)
    keep_drops = [d for d in drops if d[5] == "keep"]
    kda_drops = [d for d in drops if d[2] == "kda-only"]
    # KEEP is per slot; aggregate counts would hide a slot-local violation.
    created_by_slot = defaultdict(int)
    dropped_by_slot = defaultdict(int)
    for s in snaps:
        if s[2] == "0":
            created_by_slot[s[0]] += 1
    for d in kda_drops:
        dropped_by_slot[d[0]] += 1
    live_by_slot = {slot: created_by_slot[slot] - dropped_by_slot[slot]
                    for slot in created_by_slot}
    live_kda = sum(max(v, 0) for v in live_by_slot.values())
    # KDA-only phase snapshots are intentionally disabled on the paging path.
    # KEEP enforcement is asserted deterministically in the dedicated keep
    # phase below; the pressure-phase count is informational only.
    pressure_touches = RE_TOUCH.findall(pressure)
    touched_used = {int(t[3]) for t in pressure_touches}
    touched = max(touched_used) if touched_used else -1
    touched_drop = next((i for i, d in enumerate(drops) if int(d[3]) == touched), None)
    # A refreshed snapshot is fine whether it survives the whole burst or is
    # dropped later; it must not be the first victim while older ones exist.
    checks["touched_not_first_victim"] = bool(touched_used) and (
        touched_drop is None or any(int(d[3]) < touched for d in drops[:touched_drop]))
    if MODE == "paging":
        paged = RE_PAGED_SNAP.findall(pressure)
        checks["paged_refs_seen"] = bool(paged)
        checks["no_lru_reason"] = not any(d[5] == "lru" for d in drops)
    else:
        reasons = [d[5] for d in drops]
        earlier = [i for i, r in enumerate(reasons) if r in ("cap", "flush")]
        checks["rotation_order_ok"] = ("lru" in reasons and bool(earlier) and
                                       min(earlier) < reasons.index("lru"))
        checks["cold_flush_seen"] = "cold flush" in pressure
    print("[pressure]", json.dumps({"snaps": len(snaps), "drops": len(drops),
                                    "keep_drops": len(keep_drops), "live_kda": live_kda},
                                   ensure_ascii=False), flush=True)

    # 2b) Deterministic KEEP-pruning phase: large RAM cap and no cold flush make
    #     reason=keep the only possible KDA-only eviction path.
    if MODE == "nonpaging" and KEEP > 0:
        p, f = start("keep", {"MAYA_LING_RAM_SNAPS_GB": "16",
                              "MAYA_LING_RAM_FLUSH": "0"})
        try:
            for i in range(HELPERS):
                hp = long_prefix(f"Keep variant {i}. ")
                gen(p, 50 + i, hp, MAX_NEW)
        finally:
            kill(p, f)
        keep_log = phase_text("keep")
        keep_snaps = RE_SNAP.findall(keep_log)
        keep_phase_drops = RE_DROP.findall(keep_log)
        keep_reason_drops = [d for d in keep_phase_drops if d[5] == "keep"]
        keep_created = defaultdict(int)
        keep_dropped = defaultdict(int)
        for s in keep_snaps:
            if s[2] == "0":
                keep_created[s[0]] += 1
        for d in keep_phase_drops:
            if d[2] == "kda-only":
                keep_dropped[d[0]] += 1
        keep_live = {slot: keep_created[slot] - keep_dropped[slot]
                     for slot in keep_created}
        checks["keep_mechanism"] = (
            bool(keep_live) and bool(keep_reason_drops) and
            all(0 <= v <= KEEP for v in keep_live.values()) and
            not any(d[5] in ("cap", "flush", "lru") for d in keep_phase_drops))
        print("[keep]", json.dumps({"live_by_slot": keep_live,
                                    "keep_drops": len(keep_reason_drops)},
                                   ensure_ascii=False), flush=True)

    # 3) restart: RAM is empty, disk must hit and refresh only covered ancestors
    before_db = db_snapshot()
    p, f = start("restart")
    try:
        pp3, d3, ans3 = gen(p, 100, hit_ids, 24)
    finally:
        kill(p, f)
    restart_log = phase_text("restart")
    kv_touches = RE_KV_TOUCH.findall(restart_log)
    catalogs = RE_CATALOG.findall(restart_log)
    after_db = db_snapshot()

    def covered(toks):
        return len(toks) <= len(hit_ids) and toks == hit_ids[: len(toks)]

    covered_rids = [rid for rid, (toks, _) in before_db.items() if covered(toks)]
    uncovered_rids = [rid for rid in before_db if rid not in covered_rids]
    checks["disk_hit"] = bool(pp3 and pp3["reused"] >= MIN_HIT and d3["reused"] == pp3["reused"])
    checks["needle"] = "8675309" in ans3
    checks["disk_touch"] = any(int(t[1]) > 0 for t in kv_touches)
    checks["catalog_top"] = bool(catalogs) and int(catalogs[-1][1]) == max_ckpt_tokens()
    checks["last_used_refreshed"] = bool(covered_rids) and all(
        after_db[rid][1] >= before_db[rid][1] for rid in covered_rids) and any(
        after_db[rid][1] > before_db[rid][1] for rid in covered_rids)
    checks["descendants_unchanged"] = all(
        after_db[rid][1] == before_db[rid][1] for rid in uncovered_rids)
    print("[restart]", json.dumps({"pp": pp3, "done": d3, "needle": checks["needle"],
                                   "kv_touches": len(kv_touches), "catalog": catalogs[-1:]},
                                  ensure_ascii=False), flush=True)

    phases = ["mem", "pressure"]
    if MODE == "nonpaging" and KEEP > 0:
        phases.append("keep")
    phases.append("restart")
    all_logs = "\n".join(phase_text(x) for x in phases)
    bad = [s for s in ("missing block", "stale disk_id", "block load failed",
                       "CoW exhausted", "out of memory") if s in all_logs]
    checks["no_bad_log"] = not bad
    print("[checks]", json.dumps(checks, ensure_ascii=False), flush=True)
    print("[RESULT]", "PASS" if all(checks.values()) else "FAIL", flush=True)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
