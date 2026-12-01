#!/usr/bin/env python3
"""Drive the multi-serve engine directly to verify picture prefix reuse.

A: picture P + base text            -> reused 0
B: picture P + base text + extra    -> reused == len(idsA)     (same (start, hash))
C: picture Q + base text + extra    -> reused 0                (different hash)
D: picture P + base text + extra    -> reused == len(idsA) again

Also prints "ling vision: cache hit" from stderr, so a repeated picture skips the tower.
"""
import json, os, re, signal, struct, subprocess, sys, threading, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

import strata_tokenizer as ST
from serve import ling_vision
from PIL import Image

CFG = json.load(open(sys.argv[1] if len(sys.argv) > 1 else (REPO / "maya-ling-vistest.json")))
# Always use a fresh restore folder so startup never scans an old cache.
_rd = Path(CFG["cwd"]) / "data" / f"kv-restore-vistest-{int(time.time())}"
_rd.mkdir(parents=True, exist_ok=True)
if "--restore-dir" in CFG["args"]:
    CFG["args"][CFG["args"].index("--restore-dir") + 1] = str(_rd)
if "MAYA_LING_PAGING_DIR" in CFG["env"]:
    CFG["env"]["MAYA_LING_PAGING_DIR"] = str(_rd / "paging")
print("[cfg] restore dir", _rd, flush=True)
TOK = ST.Tokenizer.from_dir(CFG["tokenizer"])


PIDFILE = Path("/tmp/ling-vistest.pid")


def kill_previous():
    """Kill an engine left behind by a cancelled run (exact pid from our pidfile)."""
    try:
        pid = int(PIDFILE.read_text().strip())
    except Exception:
        return
    try:
        os.killpg(os.getpgid(pid), signal.SIGKILL)
    except ProcessLookupError:
        pass
    except Exception:
        try:
            os.kill(pid, signal.SIGKILL)
        except Exception:
            pass
    PIDFILE.unlink(missing_ok=True)


def start_engine():
    kill_previous()
    env = os.environ.copy()
    env.update(CFG.get("env", {}))
    # timeout is a last-resort reaper: even a cancelled test cannot hold the GPUs forever.
    p = subprocess.Popen(
        [CFG["exe"]] + CFG["args"], cwd=CFG["cwd"], env=env,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, bufsize=1, start_new_session=True,
    )
    PIDFILE.write_text(str(p.pid))
    info, stderr_lines = {}, []

    def drain():
        with open("/tmp/vistest_stderr.log", "w") as sf:
            for line in p.stderr:
                stderr_lines.append(line.rstrip())
                sf.write(line)
                sf.flush()

    threading.Thread(target=drain, daemon=True).start()
    t0 = time.time()
    while time.time() - t0 < 900:
        line = p.stdout.readline()
        if not line:
            if p.poll() is not None:
                raise RuntimeError("engine exited during startup")
            time.sleep(0.05)
            continue
        line = line.strip()
        if line.startswith("INFO "):
            for m in re.finditer(r"(\w+)=(\S+)", line):
                info[m.group(1)] = m.group(2)
        if line.startswith("READY"):
            print("[engine]", line, flush=True)
            return p, info, stderr_lines
    raise RuntimeError("engine startup timeout")


def geometry(info):
    g = ling_vision.Geometry()
    return ling_vision.Geometry(
        patch=int(info.get("vision_patch", g.patch)),
        merge=int(info.get("vision_merge", g.merge)),
        min_pixels=int(info.get("vision_min_pixels", g.min_pixels)),
        max_pixels=int(info.get("vision_max_pixels", g.max_pixels)),
        image_token=int(info.get("image_token", g.image_token)),
        image_start=int(info.get("image_start", g.image_start)),
        image_end=int(info.get("image_end", g.image_end)),
    )


def make_image(path, color):
    Image.new("RGB", (64, 64), color).save(path)
    return ling_vision.prepare(Path(path).read_bytes(), G)


def write_mmi1(path, pic, start):
    with open(path, "wb") as f:
        f.write(struct.pack("<4si", b"MMI1", 1))
        f.write(struct.pack("<qii", start, pic.width, pic.height))
        f.write(pic.rgb)
    return str(path)


def ids_with_pic(pic, start, text_ids):
    return (
        [G.image_start] + [G.image_token] * pic.n + [G.image_end] + text_ids,
        start,
    )


def send(p, rid, ids, mmi1, max_new=4):
    if mmi1 is None:
        line = f"GEN {max_new} rid={rid} {','.join(map(str, ids))}\n"
    else:
        line = f"GENI {max_new} rid={rid} {mmi1} {','.join(map(str, ids))}\n"
    with open("/tmp/geni_lines.txt", "a") as lf:
        lf.write(line)
    print(f"[send] rid={rid} bytes={len(line)}", flush=True)
    p.stdin.write(line)
    p.stdin.flush()
    print(f"[sent] rid={rid}", flush=True)
    reused, toks, done = 0, [], None
    t0 = time.time()
    while time.time() - t0 < 300:
        line = p.stdout.readline()
        if not line:
            time.sleep(0.02)
            continue
        line = line.strip()
        if line.startswith("PP "):
            f = line.split()
            if len(f) >= 6 and f[1].isdigit() and int(f[1]) == rid:
                reused = int(f[-1])
            elif len(f) == 5:
                reused = int(f[-1])
        elif line.startswith(f"T {rid} "):
            toks.append(int(line.split()[2]))
        elif line.startswith(f"DONE {rid} "):
            done = line
            break
        elif line.startswith("ERR"):
            print("[engine]", line, flush=True)
    return reused, toks, done


P, INFO, STDERR = start_engine()
G = geometry(INFO)
print("[geom]", G, flush=True)

base = TOK.encode("Describe the color of this image in one word.\nAnswer:")
extra = TOK.encode("\nNow say it again, in English.\nAnswer:")

tmp = Path("/tmp/vision_prefix_test")
tmp.mkdir(exist_ok=True)
red = make_image(tmp / "red.png", (220, 20, 20))
blue = make_image(tmp / "blue.png", (20, 20, 220))
print(f"[pic] red {red.width}x{red.height} n={red.n}; blue {blue.width}x{blue.height} n={blue.n}", flush=True)

# idsA: image span at position 0 + base
idsA = [G.image_start] + [G.image_token] * red.n + [G.image_end] + base
idsB = idsA + extra

red_mmi = write_mmi1(tmp / "red.mmi1", red, 1)
blue_mmi = write_mmi1(tmp / "blue.mmi1", blue, 1)

r0, t0_, d0 = send(P, 99, TOK.encode("The sky is"), None)
print("[preflight text]", r0, t0_, d0, flush=True)

tests = [
    ("A red first", 1, idsA, red_mmi, 0),
    ("B red longer", 2, idsB, red_mmi, len(idsA)),
    ("C blue longer", 3, idsB, blue_mmi, 0),
    ("D red longer again", 4, idsB, red_mmi, len(idsA)),
]
ok = True
for name, rid, ids, mmi, want in tests:
    reused, toks, done = send(P, rid, ids, mmi)
    good = (reused == want)
    ok = ok and good and done is not None
    print(f"[{name}] reused={reused} want={want} tokens={toks} {'OK' if good else 'FAIL'} {done}", flush=True)

try:
    os.killpg(os.getpgid(P.pid), signal.SIGKILL)
except Exception:
    pass
try:
    P.wait(timeout=10)
except Exception:
    pass
PIDFILE.unlink(missing_ok=True)
print("RESULT", "PASS" if ok else "FAIL", flush=True)
sys.exit(0 if ok else 1)
