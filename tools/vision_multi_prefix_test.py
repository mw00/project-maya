#!/usr/bin/env python3
"""Two-picture prefix reuse: (start1, hash1) and (start2, hash2) must both match.

A: red + blue at non-zero offsets                  -> reused 0
B: A + extra                                       -> reused == len(idsA)
C: A with the second picture swapped (red)          -> reused 0
D: B again                                          -> reused == len(idsA)
"""
import json, os, re, signal, struct, subprocess, sys, threading, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "tools"))
import strata_tokenizer as ST
from serve import ling_vision
from PIL import Image

CFG = json.load(open(sys.argv[1] if len(sys.argv) > 1 else (REPO / "maya-ling-vistest-nopaging.json")))
CFG["env"].pop("MAYA_LING_DBG_VIS", None)
RDIR = Path(CFG["cwd"]) / "data" / f"kv-restore-vistest-multi2-{int(time.time())}"
RDIR.mkdir(parents=True)
if "--restore-dir" in CFG["args"]:
    CFG["args"][CFG["args"].index("--restore-dir") + 1] = str(RDIR)
if "MAYA_LING_PAGING_DIR" in CFG["env"]:
    CFG["env"]["MAYA_LING_PAGING_DIR"] = str(RDIR / "paging")
TOK = ST.Tokenizer.from_dir(CFG["tokenizer"])


def start_engine():
    env = os.environ.copy(); env.update(CFG.get("env", {}))
    p = subprocess.Popen([CFG["exe"]] + CFG["args"], cwd=CFG["cwd"], env=env,
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, bufsize=1, start_new_session=True)
    err = open(f"/tmp/vm2_{int(time.time())}.err", "w")
    threading.Thread(target=lambda: [err.write(l) for l in p.stderr], daemon=True).start()
    info = {}; t0 = time.time()
    while time.time() - t0 < 600:
        line = p.stdout.readline()
        if not line: time.sleep(0.05); continue
        for m in re.finditer(r"(\w+)=(\S+)", line): info.setdefault(m.group(1), m.group(2))
        if line.startswith("READY"): return p, info
    raise RuntimeError("startup timeout")


def geom(info):
    g = ling_vision.Geometry()
    return ling_vision.Geometry(
        patch=int(info.get("vision_patch", g.patch)), merge=int(info.get("vision_merge", g.merge)),
        min_pixels=int(info.get("vision_min_pixels", g.min_pixels)), max_pixels=int(info.get("vision_max_pixels", g.max_pixels)),
        image_token=int(info.get("image_token", g.image_token)), image_start=int(info.get("image_start", g.image_start)),
        image_end=int(info.get("image_end", g.image_end)))


def pic(path, color):
    Image.new("RGB", (64, 64), color).save(path)
    return ling_vision.prepare(Path(path).read_bytes(), G)


def write_mmi1(path, pics):
    with open(path, "wb") as f:
        f.write(struct.pack("<4si", b"MMI1", len(pics)))
        for p, st in pics:
            f.write(struct.pack("<qii", st, p.width, p.height)); f.write(p.rgb)
    return str(path)


def send(p, rid, ids, mmi1, max_new=4):
    body = ",".join(map(str, ids))
    p.stdin.write(f"GENI {max_new} rid={rid} {mmi1} {body}\n"); p.stdin.flush()
    reused, done = 0, None; t0 = time.time()
    while time.time() - t0 < 300:
        ln = p.stdout.readline()
        if not ln: time.sleep(0.02); continue
        ln = ln.strip()
        if ln.startswith("PP "): reused = int(ln.split()[-1])
        elif ln.startswith(f"DONE {rid} "): done = ln; break
    return reused, done


tmp = Path("/tmp/vision_multi2"); tmp.mkdir(exist_ok=True)
P, INFO = start_engine(); G = geom(INFO)
red = pic(tmp / "red.png", (220, 20, 20))
blue = pic(tmp / "blue.png", (20, 20, 220))
red2 = pic(tmp / "red2.png", (20, 200, 20))

t0_ = TOK.encode("Look at the two images.\n")
mid = TOK.encode("\nAnd now this one.\n")
end = TOK.encode("\nWhich colors did you see?\nAnswer:")
span = lambda n: [G.image_start] + [G.image_token] * n + [G.image_end]
start1 = len(t0_) + 1
start2 = len(t0_) + 1 + red.n + 1 + len(mid) + 1
idsA = t0_ + span(red.n) + mid + span(blue.n) + end
idsB = idsA + TOK.encode("\nNow repeat it, please.\nAnswer:")
extra = idsA + span(red.n) + mid  # unused
mmiAB = write_mmi1(tmp / "ab.mmi1", [(red, start1), (blue, start2)])
mmiAR = write_mmi1(tmp / "ar.mmi1", [(red, start1), (red2, start2)])
print(f"[ids] lenA={len(idsA)} start1={start1} start2={start2} n=({red.n},{blue.n})", flush=True)

tests = [("A red+blue", 1, idsA, mmiAB, 0),
         ("B +extra", 2, idsB, mmiAB, len(idsA)),
         ("C second swapped", 3, idsB, mmiAR, 0),
         ("D +extra again", 4, idsB, mmiAB, len(idsA))]
ok = True
for name, rid, ids, mmi, want in tests:
    got, done = send(P, rid, ids, mmi)
    good = got == want and done is not None
    ok = ok and good
    print(f"[{name}] reused={got} want={want} {'OK' if good else 'FAIL'} {done}", flush=True)

try: os.killpg(os.getpgid(P.pid), signal.SIGKILL)
except Exception: pass
try: P.wait(timeout=10)
except Exception: pass
print("RESULT", "PASS" if ok else "FAIL", flush=True)
sys.exit(0 if ok else 1)
