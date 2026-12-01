#!/usr/bin/env python3
"""Three pictures, the last one at the prompt end.

A: red + blue + green(end)            -> reused 0
B: A + extra                          -> reused == len(A)  (prompt-end snapshot includes the full last image)
C: same layout, third picture swapped -> reused 0
D: B again                            -> reused == len(A)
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
RD = Path(CFG["cwd"]) / "data" / f"kv-restore-vistest-3img-{int(time.time())}"
RD.mkdir(parents=True)
if "--restore-dir" in CFG["args"]:
    CFG["args"][CFG["args"].index("--restore-dir") + 1] = str(RD)
if "MAYA_LING_PAGING_DIR" in CFG["env"]:
    CFG["env"]["MAYA_LING_PAGING_DIR"] = str(RD / "paging")
TOK = ST.Tokenizer.from_dir(CFG["tokenizer"])


def start_engine():
    env = os.environ.copy(); env.update(CFG.get("env", {}))
    p = subprocess.Popen([CFG["exe"]] + CFG["args"], cwd=CFG["cwd"], env=env,
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, bufsize=1, start_new_session=True)
    threading.Thread(target=lambda: [None for _ in p.stderr], daemon=True).start()
    info = {}; t0 = time.time()
    while time.time() - t0 < 300:
        line = p.stdout.readline()
        if not line:
            if p.poll() is not None: raise RuntimeError("engine exited")
            time.sleep(0.05); continue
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


def write_mmi1(path, pairs):
    with open(path, "wb") as f:
        f.write(struct.pack("<4si", b"MMI1", len(pairs)))
        for p, st in pairs:
            f.write(struct.pack("<qii", st, p.width, p.height)); f.write(p.rgb)
    return str(path)


def send(p, rid, ids, mmi, max_new=4):
    p.stdin.write(f"GENI {max_new} rid={rid} {mmi} {','.join(map(str, ids))}\n"); p.stdin.flush()
    reused, done, t0 = 0, None, time.time()
    while time.time() - t0 < 300:
        ln = p.stdout.readline()
        if not ln: time.sleep(0.02); continue
        ln = ln.strip()
        if ln.startswith("PP "): reused = int(ln.split()[-1])
        elif ln.startswith(f"DONE {rid} "): done = ln; break
    return reused, done


tmp = Path("/tmp/vision_3img"); tmp.mkdir(exist_ok=True)
P, INFO = start_engine(); G = geom(INFO)
red = pic(tmp / "red.png", (220, 20, 20))
blue = pic(tmp / "blue.png", (20, 20, 220))
green = pic(tmp / "green.png", (20, 200, 20))
yellow = pic(tmp / "yellow.png", (220, 220, 20))

def span(n): return [G.image_start] + [G.image_token] * n + [G.image_end]
t0_ = TOK.encode("Look at these images.\n")
t1_ = TOK.encode("\nNext image.\n")
tq = TOK.encode("\nWhich colors did you see?\nAnswer:")
starts = []
ids = list(t0_)
starts.append(len(ids) + 1); ids += span(red.n)
ids += t1_; starts.append(len(ids) + 1); ids += span(blue.n)
ids += tq;   starts.append(len(ids) + 1); ids += span(green.n)   # last image ends the prompt
idsA = ids
idsB = idsA + TOK.encode("\nRepeat them.\nAnswer:")
mmi3 = write_mmi1(tmp / "rbg.mmi1", [(red, starts[0]), (blue, starts[1]), (green, starts[2])])
mmi3x = write_mmi1(tmp / "rby.mmi1", [(red, starts[0]), (blue, starts[1]), (yellow, starts[2])])
print(f"[ids] len={len(idsA)} starts={starts} n={[red.n,blue.n,green.n]}", flush=True)

tests = [("A 3img", 1, idsA, mmi3, 0),
         ("B +extra", 2, idsB, mmi3, len(idsA)),
         ("C third swapped", 3, idsB, mmi3x, 0),
         ("D +extra again", 4, idsB, mmi3, len(idsA))]
ok = True
for name, rid, ids, mmi, want in tests:
    got, done = send(P, rid, ids, mmi)
    good = got == want and done is not None
    ok = ok and good
    print(f"[{name}] reused={got} want={want} {'OK' if good else 'FAIL'} {done}", flush=True)

try: os.killpg(os.getpgid(P.pid), signal.SIGKILL)
except Exception: pass
print("RESULT", "PASS" if ok else "FAIL", flush=True)
sys.exit(0 if ok else 1)
