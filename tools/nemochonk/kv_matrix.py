"""Serving profiles, control validation and serial CUDA timing helpers for kv_quick."""
import ctypes
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import maya_bench

ENV = {k: v for k, v in os.environ.items()
       if k.upper() in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "SYSTEMDRIVE", "PROGRAMFILES")}


def check(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Profile:
    k: int = 0
    v: int = 0
    tail: int = 0
    fit: int = 16

    @property
    def name(self):
        if self.k:
            return f"k{self.k}v{self.v}-p{self.tail}-i{self.fit}"
        return f"q8-p{self.tail}" if self.tail else "q8"

    @property
    def identity(self):
        base = f"kvarn{self.k}/kvarn{self.v}-it{self.fit}" if self.k else "q8"
        return base + "-pt" + str(self.tail) + "-d256-i4x128-g128" if self.k or self.tail else base

    def flags(self):
        kv = (["--k", f"kvarn{self.k}", "--v", f"kvarn{self.v}", "--kv-kvarn-iters", str(self.fit)]
              if self.k else ["--kv", "q8"])
        return kv + ["--kv-tail", str(self.tail)]


Q8 = Profile()


def parse_profile(name):
    if name == "q8-p1024":
        return Profile(tail=1024)
    match = re.fullmatch(r"k([2-8])v([2-8])-p(0|1024)-i(8|16)", name)
    check(match, f"unsupported candidate profile: {name}")
    return Profile(*map(int, match.groups()))


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
        return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def publish(path, obj):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as out:
        json.dump(obj, out, indent=2, allow_nan=False)
    Path(out.name).replace(path)


def tokens(path):
    rows = [list(map(int, line.split())) for line in path.read_text("ascii").splitlines()]
    check(rows and len(rows[0]) >= 8192 and all(len(r) == len(rows[0]) and min(r) >= 0 for r in rows),
          "invalid ID rows")
    return rows


def fields(line):
    return dict(x.split("=", 1) for x in line.split() if "=" in x)


def allocation(lines, ctx, serve):
    devices = {}
    for line in lines:
        if "nemochonk: KV_ALLOC " not in line:
            continue
        d = {k: int(v) for k, v in fields(line).items()}
        check(min(d.values()) >= 0 and d["ctx"] == ctx and d["resident"] <= ctx, "invalid allocation")
        check(sum(d[k] for k in ("k", "v", "index", "fp16", "mtp_kv")) == d["gpu"] + d["host"],
              "cache breakdown mismatch")
        check(devices.setdefault(d["dev"], d) == d, "variable allocation")
    check(sorted(devices) == [0, 1], "missing KV_ALLOC rank")
    ranks = [devices[0], devices[1]]
    check(sum(d["trunk"] for d in ranks) == 8 and sum(d["mtp"] for d in ranks) == int(serve)
          and all(d["tp_n"] == 1 and d["resident"] > 0 and d["gpu"] > 0 for d in ranks),
          "unexpected layer split or MTP")
    return dict(devices=ranks, cache=sum(d["gpu"] + d["host"] for d in ranks),
                placement=[[d[k] for k in ("dev", "trunk", "mtp", "resident", "idx_host")] for d in ranks])


def answer(line, prompt, output):
    f = maya_bench.reply_fields(line, False)
    check(f and f[0] == "DONE" and len(f) >= 9 and all(f[i].isdigit() for i in (1, 2, 6, 7, 8)),
          "invalid DONE")
    d = maya_bench.parse_done(f)
    check(d["prompt"] == prompt and d["produced"] == output and d["finish"] == "length"
          and d["reused"] == 0 and d["d_acc"] <= d["d_off"]
          and all(math.isfinite(d[k]) and d[k] > 0 for k in ("prompt_ms", "decode_ms")),
          "short, reused or invalid request, inspect DONE")
    return d


def rates(answers):
    return dict(pp=1000 * sum(d["prompt"] - d["reused"] for d in answers) / sum(d["prompt_ms"] for d in answers),
                tg=1000 * sum(d["produced"] for d in answers) / sum(d["decode_ms"] for d in answers))


def sample():
    state = (ctypes.c_ulonglong * 8)()
    state[0] = 64
    check(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)), "host monitor failed")
    free = subprocess.check_output(["nvidia-smi", "-i", "0,1", "--query-gpu=memory.free",
                                    "--format=csv,noheader,nounits"], env=ENV, timeout=8)
    a, b = map(int, free.split())
    return [state[2] >> 20, a, b]


def execute(cmd, work, requests, timeout):
    start = time.monotonic()
    initial = sample()
    check(initial[0] > 55000 and min(initial[1:]) > 22500, "insufficient initial free memory")
    stop = threading.Event()
    failure = []
    minimum = initial.copy()
    with (work / "stderr").open("wb") as err, (work / "stdout").open("wb") as out, \
            (work / "free-mib").open("w") as samples, \
            subprocess.Popen(cmd, cwd=work, env=ENV, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err) as p:
        def watch():
            try:
                while not stop.is_set():
                    free = sample()
                    minimum[:] = map(min, minimum, free)
                    elapsed = time.monotonic() - start
                    print(round(elapsed, 3), *free, file=samples, flush=True)
                    check(free[0] >= 5000 and min(free[1:]) >= 220 and elapsed < timeout, "protective stop")
                    stop.wait(.45)
            except Exception as exc:
                failure.append(type(exc).__name__)
                p.kill()

        thread = threading.Thread(target=watch)
        thread.start()
        done = []
        ready = False
        try:
            for raw in p.stdout:
                out.write(raw)
                out.flush()
                line = raw.decode("ascii", "replace")
                if line.startswith("READY "):
                    check(not ready and line.split()[1] == "32768" and "multi=" not in line, "wrong READY")
                    ready = True
                elif line.startswith("DONE "):
                    check(ready and len(done) < len(requests), "unexpected DONE")
                    ids, n = requests[len(done)]
                    done.append(answer(line, len(ids), n))
                else:
                    check(not line.startswith("ERR "), "engine rejected request")
                    continue
                if len(done) < len(requests):
                    ids, n = requests[len(done)]
                    msg = maya_bench.gen_line(n, ids, False)
                else:
                    msg = "QUIT\n"
                p.stdin.write(msg.encode("ascii"))
                p.stdin.flush()
            code = p.wait()
        finally:
            if p.poll() is None:
                p.kill()
            stop.set()
            thread.join()
    check(not failure and code == 0 and len(done) == len(requests), "engine or monitor failed")
    return dict(seconds=time.monotonic() - start, initial_free_mib=initial, min_free_mib=minimum,
                peak_delta_mib=[x - y for x, y in zip(initial, minimum)], answers=done)


def control_args(directory):
    manifest = read(directory / "manifest.json")
    args = read(directory / "args.json")
    check(args == manifest["args"] and args[0] == "--serve" and manifest["parallel"] == 1,
          "control arguments mismatch")
    flags = dict(zip(args[1::2], args[2::2]))
    models = manifest["models"]
    check(len(models) == 4 and len(args) == 19 and flags == {
        "--model": models[0]["path"], "--mtp": models[3]["path"], "--ablate": models[2]["path"],
        "--backend": "cuda", "--gpus": "0,1", "--drafting": "auto", "--ablate-default": "off",
        "--max-context": "524288", "--kv": "q8"}, "unsupported control")
    for model in models:
        path = Path(model["path"])
        check(path.is_absolute() and path.stat().st_size == model["bytes"]
              and digest(path) == model["sha256"].lower(), "control model hash mismatch")
    flags.pop("--kv")
    flags["--max-context"] = "32768"
    return flags, models
