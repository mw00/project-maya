#!/usr/bin/env python3
"""Cross-restart picture prefix reuse (disk snapshots carry (start, hash)).

Run 1: red picture + base prompt -> save a disk checkpoint at the prompt boundary.
Run 2 (new engine, same restore dir): red + base + extra -> reused == len(idsA);
                                     blue + base + extra -> reused 0.
"""
import json, os, re, signal, struct, subprocess, sys, threading, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

import strata_tokenizer as ST
from serve import ling_vision
from PIL import Image

CFG = json.load(open(sys.argv[1] if len(sys.argv) > 1 else (REPO / "maya-ling-vistest-nopaging.json")))
CFG["env"].pop("MAYA_LING_DBG_VIS", None)
RUN_TAG = str(int(time.time()))
RDIR = Path(CFG["cwd"]) / "data" / f"kv-restore-vistest-restart-{RUN_TAG}"
RDIR.mkdir(parents=True)
if "--restore-dir" in CFG["args"]:
    CFG["args"][CFG["args"].index("--restore-dir") + 1] = str(RDIR)
# Segmented disk snapshots (SQLite + content-addressed segment files) live under this root.
if "MAYA_LING_PAGING_DIR" in CFG["env"]:
    CFG["env"]["MAYA_LING_PAGING_DIR"] = str(RDIR / "paging")
print("[cfg] restore dir", RDIR, flush=True)
TOK = ST.Tokenizer.from_dir(CFG["tokenizer"])
PIDFILE = Path(f"/tmp/ling-vistest-restart-{RUN_TAG}.pid")


def kill_engine(p):
    try:
        os.killpg(os.getpgid(p.pid), signal.SIGKILL)
    except Exception:
        pass
    try:
        p.wait(timeout=10)
    except Exception:
        pass


def start_engine():
    env = os.environ.copy()
    env.update(CFG.get("env", {}))
    p = subprocess.Popen([CFG["exe"]] + CFG["args"], cwd=CFG["cwd"], env=env,
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, bufsize=1, start_new_session=True)
    PIDFILE.write_text(str(p.pid))
    err = open(f"/tmp/vistest_restart_{RUN_TAG}.err", "a")
    threading.Thread(target=lambda: [err.write(l) for l in p.stderr], daemon=True).start()
    info = {}
    t0 = time.time()
    while time.time() - t0 < 600:
        line = p.stdout.readline()
        if not line:
            time.sleep(0.05)
            continue
        for m in re.finditer(r"(\w+)=(\S+)", line):
            info.setdefault(m.group(1), m.group(2))
        if line.startswith("READY"):
            print("[engine ready]", line.strip(), flush=True)
            return p, info
    raise RuntimeError("startup timeout")


def geometry(info):
    g = ling_vision.Geometry()
    return ling_vision.Geometry(
        patch=int(info.get("vision_patch", g.patch)), merge=int(info.get("vision_merge", g.merge)),
        min_pixels=int(info.get("vision_min_pixels", g.min_pixels)),
        max_pixels=int(info.get("vision_max_pixels", g.max_pixels)),
        image_token=int(info.get("image_token", g.image_token)),
        image_start=int(info.get("image_start", g.image_start)),
        image_end=int(info.get("image_end", g.image_end)))


def make_image(path, color, G):
    Image.new("RGB", (64, 64), color).save(path)
    return ling_vision.prepare(Path(path).read_bytes(), G)


def write_mmi1(path, pic):
    with open(path, "wb") as f:
        f.write(struct.pack("<4si", b"MMI1", 1))
        f.write(struct.pack("<qii", 1, pic.width, pic.height))
        f.write(pic.rgb)
    return str(path)


def send(p, rid, ids, mmi1=None, max_new=4):
    body = ",".join(map(str, ids))
    line = f"GEN {max_new} rid={rid} {body}\n" if mmi1 is None else f"GENI {max_new} rid={rid} {mmi1} {body}\n"
    p.stdin.write(line)
    p.stdin.flush()
    reused, done = 0, None
    t0 = time.time()
    while time.time() - t0 < 300:
        ln = p.stdout.readline()
        if not ln:
            time.sleep(0.02)
            continue
        ln = ln.strip()
        if ln.startswith("PP "):
            f = ln.split()
            reused = int(f[-1])
        elif ln.startswith(f"DONE {rid} "):
            done = ln
            break
        elif ln.startswith("ERR"):
            print("[engine]", ln, flush=True)
    return reused, done


tmp = Path("/tmp/vision_restore_test")
tmp.mkdir(exist_ok=True)

# ---- run 1: build the disk checkpoint ----
p, info = start_engine()
G = geometry(info)
red = make_image(tmp / "red.png", (220, 20, 20), G)
base = TOK.encode("Describe the color of this image in one word.\nAnswer:")
idsA = [G.image_start] + [G.image_token] * red.n + [G.image_end] + base
red_mmi = write_mmi1(tmp / "red.mmi1", red)
r1, d1 = send(p, 1, idsA, red_mmi)
print(f"[run1] reused={r1} {d1}", flush=True)
kill_engine(p)
time.sleep(2)
saved = list(RDIR.rglob("*"))
print(f"[run1] restore dir entries={len(saved)}", flush=True)

# ---- run 2: fresh engine, same restore dir ----
p, info = start_engine()
G = geometry(info)
blue = make_image(tmp / "blue.png", (20, 20, 220), G)
idsB = idsA + TOK.encode("\nNow say it again, in English.\nAnswer:")
blue_mmi = write_mmi1(tmp / "blue.mmi1", blue)
r2, d2 = send(p, 2, idsB, red_mmi)
r3, d3 = send(p, 3, idsB, blue_mmi)
kill_engine(p)
PIDFILE.unlink(missing_ok=True)
ok = (r2 == len(idsA) and r3 == 0 and d2 and d3)
print(f"[run2] red reused={r2} want={len(idsA)}; blue reused={r3} want=0", flush=True)
print("RESULT", "PASS" if ok else "FAIL", flush=True)
sys.exit(0 if ok else 1)
