#!/usr/bin/env python3
"""End-to-end picture prefix reuse through serve/server.py (real chat template + HTTP).

turn1: red image + question          -> engine reused 0
turn2: same history + follow-up       -> engine reused > 0
turn3: blue image, same text/history  -> engine reused 0
Also checks the vision row cache hits (red twice, blue misses).
"""
import base64, io, json, os, re, signal, subprocess, sys, time, urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from PIL import Image

BASE = json.load(open(sys.argv[1] if len(sys.argv) > 1 else (REPO / "maya-ling-vistest-nvfp4-paging.json")))
PORT = int(os.environ.get("VPORT", "7213"))
RUN = int(time.time())
RD = Path(BASE["cwd"]) / "data" / f"serve-vis-{RUN}"
RD.mkdir(parents=True)
args = list(BASE["args"])
if "--restore-dir" in args:
    args[args.index("--restore-dir") + 1] = str(RD)
env = dict(BASE.get("env", {}))
if "MAYA_LING_PAGING_DIR" in env:
    env["MAYA_LING_PAGING_DIR"] = str(RD / "paging")
CFG = dict(BASE)
CFG["args"] = args
env["MAYA_LING_DBG_VIS"] = "1"
CFG["env"] = env
CFG["log"] = str(RD / "engine.log")
CFG["port"] = PORT
CFG_PATH = RD / "cfg.json"
json.dump(CFG, open(CFG_PATH, "w"), indent=1)
LOG = Path(CFG["log"])


def png(color):
    b = io.BytesIO(); Image.new("RGB", (128, 128), color).save(b, "PNG"); return b.getvalue()


def data_url(raw):
    return "data:image/png;base64," + base64.b64encode(raw).decode()


def post(messages, max_tokens=16, temperature=0.0):
    body = json.dumps({"model": CFG.get("model_name", "ling-3.2-air"), "messages": messages,
                       "max_tokens": max_tokens, "temperature": temperature, "stream": False,
                       "reasoning_effort": "none"}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read())


def start_server():
    slog = open(RD / "server.log", "w")
    p = subprocess.Popen([str(REPO / ".venv/bin/python"), "serve/server.py", "--engine", "maya",
                          "--config", str(CFG_PATH), "--port", str(PORT)],
                         cwd=REPO, stdout=slog, stderr=slog, start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < 600:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
                if json.loads(r.read()).get("status") in ("ok", "ready", "healthy"):
                    return p
        except Exception:
            pass
        if p.poll() is not None:
            raise RuntimeError("server exited; see " + str(RD / "server.log"))
        time.sleep(1)
    raise RuntimeError("server health timeout")


def pp_reused_after(offset):
    """Multi-serve does not tee PP to the log; the prompt line has pos0 (= reused)."""
    if not LOG.exists():
        return None
    lines = LOG.read_text(errors="replace").splitlines()[offset:]
    for ln in reversed(lines):
        m = re.search(r"ling prompt: tok=\d+ pos0=(\d+)", ln)
        if m:
            return int(m.group(1))
    return None


def log_len():
    return len(LOG.read_text(errors="replace").splitlines()) if LOG.exists() else 0


def cache_hits(offset):
    if not LOG.exists():
        return 0
    return sum(1 for ln in LOG.read_text(errors="replace").splitlines()[offset:] if "ling vision: cache hit" in ln)


def msg(text, img):
    return [{"role": "user", "content": [
        {"type": "text", "text": text},
        {"type": "image_url", "image_url": {"url": data_url(img)}}]}]


def answer(resp):
    return (resp.get("choices", [{}])[0].get("message", {}) or {}).get("content", "")


S = start_server()
try:
    red, blue = png((220, 20, 20)), png((20, 20, 220))
    q = "What color is this image? Answer with one word."
    # >1024+512 tokens so serve sends tail/marks restore points (RESTORE_LEAST=1024, tail=512).
    doc = ("The archive describes many regional markets, their annual growth and the people who work there. " * 60)
    m1 = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": data_url(red)}},
        {"type": "text", "text": doc + "\n" + q}]}]

    off = log_len(); r1 = post(m1)
    t1 = answer(r1); re1 = pp_reused_after(off); h1 = cache_hits(off)
    print(f"[turn1] answer={t1!r} reused={re1} cache_hits={h1}", flush=True)
    if not t1: print("[turn1 raw]", json.dumps(r1)[:800], flush=True)

    m2 = m1 + [{"role": "assistant", "content": t1 or "red"},
               {"role": "user", "content": "Repeat the color. Answer with one word."}]
    off = log_len(); r2 = post(m2)
    t2 = answer(r2); re2 = pp_reused_after(off); h2 = cache_hits(off)
    print(f"[turn2] answer={t2!r} reused={re2} cache_hits={h2}", flush=True)

    m3 = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": data_url(blue)}},
        {"type": "text", "text": doc + "\n" + q}]}] + [{"role": "assistant", "content": t2 or "red"},
        {"role": "user", "content": "Repeat the color. Answer with one word."}]
    off = log_len(); r3 = post(m3)
    t3 = answer(r3); re3 = pp_reused_after(off); h3 = cache_hits(off)
    print(f"[turn3] answer={t3!r} reused={re3} cache_hits={h3}", flush=True)

    ok = (re1 == 0 and re2 and re2 > 0 and re3 == 0 and h2 >= 1 and h3 == 0)
    print("RESULT", "PASS" if ok else "FAIL", flush=True)
finally:
    try: os.killpg(os.getpgid(S.pid), signal.SIGKILL)
    except Exception: pass
    try: S.wait(timeout=10)
    except Exception: pass
sys.exit(0 if ok else 1)
