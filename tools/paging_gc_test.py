#!/usr/bin/env python3
"""Paging-dir capacity eviction + corrupt-segment self-heal.

A KDA checkpoint is ~78 MiB regardless of prompt length, so the cap must hold a few.
1) cap=200 MiB, four distinct prompts: index must keep ~2 ckpts and evict older ones.
2) corrupt the newest ckpt's segment; restart: gc must expire it, keep the rest, and
   a fresh engine must still answer.
"""
import json, os, re, signal, sqlite3, subprocess, sys, threading, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "tools"))
import strata_tokenizer as ST

CFG = json.load(open(sys.argv[1] if len(sys.argv) > 1 else (REPO / "maya-ling-vistest-nvfp4-paging.json")))
CFG["env"].pop("MAYA_LING_DBG_VIS", None)
ROOT = Path(CFG["cwd"]) / "data" / f"kv-gc-test-{int(time.time())}"
ROOT.mkdir(parents=True)
PD = ROOT / "paging"
if "--restore-dir" in CFG["args"]:
    CFG["args"][CFG["args"].index("--restore-dir") + 1] = str(ROOT)
if "--restore-dir-max-mb" in CFG["args"]:
    CFG["args"][CFG["args"].index("--restore-dir-max-mb") + 1] = "200"
CFG["env"]["MAYA_LING_PAGING_DIR"] = str(PD)
TOK = ST.Tokenizer.from_dir(CFG["tokenizer"])
ERR = ROOT / "engine.err"
CAP = 200 * 1024 * 1024


def start():
    env = os.environ.copy(); env.update(CFG.get("env", {}))
    p = subprocess.Popen([CFG["exe"]] + CFG["args"], cwd=CFG["cwd"], env=env,
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, bufsize=1, start_new_session=True)
    f = open(ERR, "a")
    threading.Thread(target=lambda: [f.write(l) for l in p.stderr], daemon=True).start()
    t0 = time.time()
    while time.time() - t0 < 300:
        line = p.stdout.readline()
        if not line:
            if p.poll() is not None: raise RuntimeError("engine exited")
            time.sleep(0.05); continue
        if line.startswith("READY"): return p
    raise RuntimeError("startup timeout")


def send(p, rid, ids, max_new=2):
    p.stdin.write(f"GEN {max_new} rid={rid} {','.join(map(str, ids))}\n"); p.stdin.flush()
    t0 = time.time()
    while time.time() - t0 < 300:
        ln = p.stdout.readline()
        if not ln: time.sleep(0.02); continue
        if ln.startswith(f"DONE {rid} "): return ln.strip()
    return None


def kill(p):
    try: os.killpg(os.getpgid(p.pid), signal.SIGKILL)
    except Exception: pass
    try: p.wait(timeout=10)
    except Exception: pass


def db():
    return sqlite3.connect(f"file:{PD/'index.db'}?mode=ro", uri=True)


def count():
    try:
        c = db(); n = c.execute("select count(*) from kv_ckpt").fetchone()[0]; c.close(); return n
    except Exception:
        return -1


def newest_seg():
    c = db()
    row = c.execute("select s.seg_hash from kv_ckpt_seg s join kv_ckpt k using(rid) order by k.last_used desc limit 1").fetchone()
    c.close(); return row[0] if row else None


def dir_bytes():
    return sum(f.stat().st_size for f in PD.rglob("*") if f.is_file())


para = ("The quarterly archive lists regional markets, their annual growth, and the people who work there. " * 40)
ok = True
P = start()
for i in range(4):
    ids = TOK.encode(f"Document {i}. " + para + f"\nSummarize document {i} in one word.\nAnswer:")
    d = send(P, 100 + i, ids)
    print(f"[fill {i}] tokens={len(ids)} ckpt={count()} bytes={dir_bytes()/1e6:.1f}MB {d}", flush=True)
    if d is None: ok = False
n_fill = count()
size_fill = dir_bytes()
ok = ok and 1 <= n_fill <= 3 and size_fill <= CAP + 90 * 1024 * 1024
print(f"[after fill] ckpt={n_fill} bytes={size_fill/1e6:.1f}MB (cap 200MB)", flush=True)
victim = newest_seg()
print(f"[victim] newest segment={victim}", flush=True)
kill(P)

seg = PD / "segments" / f"{victim}.seg"
raw = bytearray(seg.read_bytes()); mid = len(raw) // 2
for j in range(mid, min(mid + 4096, len(raw))): raw[j] = 0
seg.write_bytes(raw)
print(f"[corrupt] {seg.name} ({len(raw)} bytes)", flush=True)

P = start(); time.sleep(1); kill(P)
err = ERR.read_text(errors="replace").splitlines()
gc = [ln for ln in err if "gc expired" in ln or "gc failed" in ln]
n_after = count()
print(f"[restart-load] ckpt={n_after} gc={gc[-2:]}", flush=True)
ok = ok and n_after < n_fill and gc and all("gc failed" not in x for x in gc)

P = start()
d = send(P, 200, TOK.encode("After recovery: say hello.\nAnswer:"))
print(f"[post-gc serve] {d}", flush=True)
kill(P)
ok = ok and d is not None
print("RESULT", "PASS" if ok else "FAIL", flush=True)
sys.exit(0 if ok else 1)
