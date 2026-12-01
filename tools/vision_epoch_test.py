#!/usr/bin/env python3
"""Regression for the disk-restore epoch bump (review P1-1).

run1: save a BLUE-picture disk checkpoint at the prompt boundary, then exit.
run2 (same restore dir):
  A: RED picture prompt, generate >512 tokens -> creates a KDA-only checkpoint (has_mla=0)
     at n = prompt+~512 on the running slot's epoch.
  B: BLUE picture prompt -> only the disk checkpoint matches (RAM has red signatures),
     so the arena is rewritten from disk.
  C: RED prompt + A's first 512 generated tokens -> would zero-copy that stale KDA-only
     checkpoint if the disk restore had not bumped the epoch.
Expected: B reused=19 (disk); C must NOT restore the 531-token KDA checkpoint with
"zero-copy" (it may mla-copy the 19-token prompt-boundary checkpoint instead).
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
RUN = int(time.time())
RDIR = Path(CFG["cwd"]) / "data" / f"kv-restore-vistest-epoch-{RUN}"
RDIR.mkdir(parents=True)
if "--restore-dir" in CFG["args"]:
    CFG["args"][CFG["args"].index("--restore-dir") + 1] = str(RDIR)
if "MAYA_LING_PAGING_DIR" in CFG["env"]:
    CFG["env"]["MAYA_LING_PAGING_DIR"] = str(RDIR / "paging")
TOK = ST.Tokenizer.from_dir(CFG["tokenizer"])
ERRLOG = Path(f"/tmp/vepoch_{RUN}.err")


def start_engine():
    env = os.environ.copy(); env.update(CFG.get("env", {}))
    p = subprocess.Popen([CFG["exe"]] + CFG["args"], cwd=CFG["cwd"], env=env,
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, bufsize=1, start_new_session=True)
    f = open(ERRLOG, "a")
    threading.Thread(target=lambda: [f.write(l) for l in p.stderr], daemon=True).start()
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


def write_mmi1(path, pic):
    with open(path, "wb") as f:
        f.write(struct.pack("<4si", b"MMI1", 1))
        f.write(struct.pack("<qii", 1, pic.width, pic.height)); f.write(pic.rgb)
    return str(path)


def send(p, rid, ids, mmi1, max_new=2):
    body = ",".join(map(str, ids))
    p.stdin.write(f"GENI {max_new} rid={rid} {mmi1} {body}\n"); p.stdin.flush()
    reused, toks, done = 0, [], None; t0 = time.time()
    while time.time() - t0 < 300:
        ln = p.stdout.readline()
        if not ln: time.sleep(0.02); continue
        ln = ln.strip()
        if ln.startswith("PP "): reused = int(ln.split()[-1])
        elif ln.startswith(f"T {rid} "): toks.append(int(ln.split()[2]))
        elif ln.startswith(f"DONE {rid} "): done = ln; break
    return reused, toks, done


def kill(p):
    try: os.killpg(os.getpgid(p.pid), signal.SIGKILL)
    except Exception: pass
    try: p.wait(timeout=10)
    except Exception: pass


tmp = Path("/tmp/vision_epoch"); tmp.mkdir(exist_ok=True)
red = None

# ---- run1: blue disk checkpoint ----
P, INFO = start_engine(); G = geom(INFO)
red = pic(tmp / "red.png", (220, 20, 20))
blue = pic(tmp / "blue.png", (20, 20, 220))
base = TOK.encode("Describe the color of this image.\nAnswer:")
idsBlue = [G.image_start] + [G.image_token] * blue.n + [G.image_end] + base
idsRed = [G.image_start] + [G.image_token] * red.n + [G.image_end] + base
blue_mmi = write_mmi1(tmp / "blue.mmi1", blue)
red_mmi = write_mmi1(tmp / "red.mmi1", red)
r, _, d = send(P, 1, idsBlue, blue_mmi, max_new=2)
print(f"[run1] blue setup reused={r} {d}", flush=True)
kill(P); time.sleep(1)

# ---- run2 ----
P, INFO = start_engine(); G = geom(INFO)
long_tail = TOK.encode("\nRepeat the word test two thousand times, separated by spaces.\n")
idsA = idsRed + long_tail
rA, toksA, dA = send(P, 10, idsA, red_mmi, max_new=700)
print(f"[run2 A] reused={rA} generated={len(toksA)} {dA}", flush=True)

idsB = idsBlue + TOK.encode("\nSay hello.\nAnswer:")
rB, _, dB = send(P, 11, idsB, blue_mmi, max_new=2)
print(f"[run2 B/disk] reused={rB} {dB}", flush=True)

if len(toksA) < 520:
    print("[skip] A generated fewer than 520 tokens (EOS); cannot build the stale KDA prefix", flush=True)
    kill(P)
    print("RESULT SKIP", flush=True)
    sys.exit(0)

idsC = idsA + toksA[:512] + TOK.encode("\nContinue.\nAnswer:")
rC, _, dC = send(P, 12, idsC, red_mmi, max_new=2)
kill(P)

err = ERRLOG.read_text(errors="replace")
zero531 = re.search(r"restored slot=\d+ reused=5\d\d \(zero-copy\)", err)
print(f"[run2 C] reused={rC} {dC}", flush=True)
print(f"[check] zero-copy of ~531-token KDA checkpoint: {'FOUND (BAD)' if zero531 else 'none (good)'}", flush=True)
ok = (rB == len(idsBlue) and dC is not None and zero531 is None)
print("RESULT", "PASS" if ok else "FAIL", flush=True)
sys.exit(0 if ok else 1)
