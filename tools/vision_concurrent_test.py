#!/usr/bin/env python3
"""Four concurrent picture conversations (4 slots).

wave1: 4 different pictures, prompt A            -> each reused 0
wave2: same 4 pictures, prompt B = A + extra     -> each reused == len(A)
wave3: 4 requests all RED, prompt B              -> each reused == len(B) (same shared snapshot)
Also checks the four wave1/wave2 answers are pairwise distinct (no KV cross-talk).
"""
import json, os, re, signal, struct, subprocess, sys, threading, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "tools"))
import strata_tokenizer as ST
from serve import ling_vision
from PIL import Image

CFG = json.load(open(sys.argv[1] if len(sys.argv) > 1 else (REPO / "maya-ling-vistest-4seq-nvfp4-paging.json")))
CFG["env"].pop("MAYA_LING_DBG_VIS", None)
RD = Path(CFG["cwd"]) / "data" / f"kv-restore-vistest-4way-{int(time.time())}"
RD.mkdir(parents=True)
if "--restore-dir" in CFG["args"]:
    CFG["args"][CFG["args"].index("--restore-dir") + 1] = str(RD)
if "MAYA_LING_PAGING_DIR" in CFG["env"]:
    CFG["env"]["MAYA_LING_PAGING_DIR"] = str(RD / "paging")
TOK = ST.Tokenizer.from_dir(CFG["tokenizer"])


class Eng:
    def __init__(self):
        env = os.environ.copy(); env.update(CFG.get("env", {}))
        self.p = subprocess.Popen([CFG["exe"]] + CFG["args"], cwd=CFG["cwd"], env=env,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  text=True, bufsize=1, start_new_session=True)
        self.info = {}; self.reused = {}; self.toks = {}; self.done = {}; self.ev = {}
        threading.Thread(target=self._err, daemon=True).start()
        t0 = time.time()
        while time.time() - t0 < 300:
            line = self.p.stdout.readline()
            if not line:
                if self.p.poll() is not None:
                    raise RuntimeError("engine exited during startup")
                time.sleep(0.05); continue
            for m in re.finditer(r"(\w+)=(\S+)", line): self.info.setdefault(m.group(1), m.group(2))
            if line.startswith("READY"):
                print("[ready]", line.strip(), flush=True)
                break
        threading.Thread(target=self._read, daemon=True).start()

    def _err(self):
        f = open("/tmp/v4way_engine.err", "w")
        for line in self.p.stderr:
            f.write(line); f.flush()
            if "ERR" in line or "exhaust" in line or "NaN" in line:
                print("[engine]", line.rstrip(), flush=True)

    def _read(self):
        for line in self.p.stdout:
            f = line.split()
            if not f: continue
            if f[0] == "PP":
                self.reused[int(f[1])] = int(f[-1])
            elif f[0] == "T" and len(f) >= 3:
                self.toks.setdefault(int(f[1]), []).append(int(f[2]))
            elif f[0] == "DONE":
                rid = int(f[1]); self.done[rid] = line.strip(); self.ev[rid].set()
            elif f[0] == "ERR":
                print("[engine]", line.rstrip(), flush=True)

    def send(self, rid, ids, mmi, max_new=6):
        self.ev[rid] = threading.Event()
        body = ",".join(map(str, ids))
        self.p.stdin.write(f"GENI {max_new} rid={rid} {mmi} {body}\n")
        self.p.stdin.flush()

    def wait(self, rids, timeout=300):
        for rid in rids:
            if not self.ev[rid].wait(timeout):
                return False
        return True

    def kill(self):
        try: os.killpg(os.getpgid(self.p.pid), signal.SIGKILL)
        except Exception: pass


def geom(info):
    g = ling_vision.Geometry()
    return ling_vision.Geometry(
        patch=int(info.get("vision_patch", g.patch)), merge=int(info.get("vision_merge", g.merge)),
        min_pixels=int(info.get("vision_min_pixels", g.min_pixels)), max_pixels=int(info.get("vision_max_pixels", g.max_pixels)),
        image_token=int(info.get("image_token", g.image_token)), image_start=int(info.get("image_start", g.image_start)),
        image_end=int(info.get("image_end", g.image_end)))


def pic(path, color, G):
    Image.new("RGB", (64, 64), color).save(path)
    return ling_vision.prepare(Path(path).read_bytes(), G)


def write_mmi1(path, pic):
    with open(path, "wb") as f:
        f.write(struct.pack("<4si", b"MMI1", 1))
        f.write(struct.pack("<qii", 1, pic.width, pic.height)); f.write(pic.rgb)
    return str(path)


tmp = Path("/tmp/vision_4way"); tmp.mkdir(exist_ok=True)
E = Eng(); G = geom(E.info)
colors = {1: ("red", (220, 20, 20)), 2: ("blue", (20, 20, 220)), 3: ("green", (20, 200, 20)), 4: ("yellow", (220, 220, 20))}
pics = {rid: pic(tmp / f"{name}.png", col, G) for rid, (name, col) in colors.items()}
mmis = {}
for rid, p in pics.items():
    mmis[rid] = write_mmi1(tmp / f"{colors[rid][0]}.mmi1", p)
q = TOK.encode("What color is this image? Answer with one word.\n")
idsA = {rid: [G.image_start] + [G.image_token] * p.n + [G.image_end] + q for rid, p in pics.items()}
extra = TOK.encode("\nNow repeat the color.\nAnswer:")
idsB = {rid: idsA[rid] + extra for rid in pics}

ok = True
# wave 1: four different pictures, concurrent
print("[wave1] sending", flush=True)
for rid in pics: E.send(rid, idsA[rid], mmis[rid], max_new=6)
print("[wave1] waiting", flush=True)
E.wait(list(pics))
r1 = {rid: E.reused.get(rid, -1) for rid in pics}
a1 = {rid: TOK.decode(E.toks.get(rid, [])) for rid in pics}
print("[wave1] reused", r1, "answers", a1, flush=True)
ok &= all(r1[rid] == 0 for rid in pics) and len({a1[r] for r in pics}) == 4

# wave 2: same pictures, longer prompt
for rid in pics: E.send(rid + 10, idsB[rid], mmis[rid], max_new=6)
E.wait([rid + 10 for rid in pics])
r2 = {rid + 10: E.reused.get(rid + 10, -1) for rid in pics}
print("[wave2] reused", r2, "want", len(idsA[1]), flush=True)
ok &= all(r2[rid + 10] == len(idsA[1]) for rid in pics)

# wave 3: all RED, prompt C = B + another line (concurrent import of the same B snapshot)
extra2 = TOK.encode("\nSay it once more.\nAnswer:")
idsC = idsB[1] + extra2
for i in range(4):
    E.send(100 + i, idsC, mmis[1], max_new=6)
E.wait([100 + i for i in range(4)])
r3 = {100 + i: E.reused.get(100 + i, -1) for i in range(4)}
print("[wave3] reused", r3, "want", len(idsB[1]), flush=True)
ok &= all(v == len(idsB[1]) for v in r3.values())

E.kill()
print("RESULT", "PASS" if ok else "FAIL", flush=True)
sys.exit(0 if ok else 1)
