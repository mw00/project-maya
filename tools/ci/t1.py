#!/usr/bin/env python3
"""tools/ci/t1.py - the T1 quick check of one build: the model loaded once at a small context, three fixed greedy
requests (a short question, a ~2K-token text to summarise, a code request), the hash of the answers' token ids and the
engine's own speed figures; one line appended to a results table.  tools/ci/check.sh calls it (the build and the GPU
lanes are its part); nothing here measures a publishable speed - that is ./maya.sh --bench.

    python tools/ci/t1.py --tree <build folder> --config <maya-*.json> --gpus 0 [--ctx 16384] [--env K=V ...]
                          [--arg "--tp 2" ...] [--drop --draft ...] [--label text] [--results file] [--logs folder]

The config is any maya-<model>.json a setup wrote; it is read for the other build too: its own folder (its "cwd") is
replaced by --tree in the engine binary, the arguments and the environment.  --gpus, --ctx, --env, --arg and --drop
change this run only.  The expert profile a start reads and rewrites (GLM, DeepSeek) is this run's own copy of the
build's shipped one, so every run starts from the same state and lanes never share it (--keep-learned: the config's
own file, as an installed model runs).
Exit code: 0 ran, 2 the engine failed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
QUESTION = "Explain in three sentences why the sky is blue."
SUMMARY = "\n\nSummarise the text above in five bullet points."
CODE = ("Write a Python function parse_duration(text) that turns strings like '1h 30m', '45s' or '2d 4h' into "
        "seconds, raises ValueError on anything else, and add three unit tests.")
NEW_TOKENS = (96, 96, 192)          # (the answers: short, after the 2K text, the code)
SPEED_LINE = re.compile(r"tok/s|tokens/s|VRAM before the expert pool|KDA graphs|vram_slots|drafting:|granted per alloc",
                        re.I)


def family_of(cfg: dict) -> str:
    fam = (cfg.get("installer") or {}).get("family") or ""
    exe = Path(str(cfg.get("exe") or "").replace("\\", "/")).name.removesuffix(".exe")   # (a Windows config too)
    return fam or {"maya-ds4": "deepseek", "maya-ik2": "ik2", "maya-mm3": "minimax", "maya-hy4": "hy4",
                   "maya-ling": "ling", "maya-qwen4moe": "qwen4moe"}.get(exe, "glm")


# Qwen4-35B-A3B's chat template where its tokenizer folder has none: Maya's copy, else the one vendored with the
# specification (the same bytes as the GGUF's tokenizer.chat_template)
QWEN4_TEMPLATES = ("tools/qwen4/chat_template.jinja", "ref/llama.cpp-qwen4/models/templates/Qwen4-35B-A3B.jinja")


def template_file(family: str, tree: Path, tokenizer_dir: Path) -> Path:
    """The chat template a run renders with: the tokenizer folder's own, else the family's in the build's tree."""
    path = tokenizer_dir / "chat_template.jinja"
    if path.exists():
        return path
    if family == "qwen4moe":                           # (tools/qwen4/, not tools/qwen4moe/)
        return next((tree / p for p in QWEN4_TEMPLATES if (tree / p).is_file()), tree / QWEN4_TEMPLATES[0])
    return tree / "tools" / family / "chat_template.jinja"


def chat_format(family: str, tree: Path, tokenizer_dir: Path):
    """The question in the model family's own chat format, thinking off (as ./maya.sh --bench asks)."""
    if family == "deepseek":
        return "<｜begin▁of▁sentence｜><｜User｜>{}<｜Assistant｜></think>".format
    if family == "glm":
        return "[gMASK]<sop><|user|>\n{}<|assistant|>\n</think>".format
    from serve.frontend import ChatTemplate
    tpl = ChatTemplate(template_file(family, tree, tokenizer_dir))
    if family == "ik2":
        return lambda q: tpl.render([{"role": "user", "content": q}], reasoning_effort="none",
                                    enable_thinking=False) + "<|message_model|><|content_text|>"
    return lambda q: tpl.render([{"role": "user", "content": q}], enable_thinking=False)


def retarget(cfg: dict, tree: Path) -> dict:
    """The config for the build in `tree`: every path under the config's own folder moved there."""
    src = str(cfg.get("cwd") or "").rstrip("/")
    c = json.loads(json.dumps(cfg))
    if src and Path(src) != tree:
        swap = lambda v: (str(tree) + v[len(src):]) if isinstance(v, str) and (v == src or v.startswith(src + "/")) else v  # noqa
        c["exe"], c["cwd"] = swap(c["exe"]), str(tree)
        c["args"] = [swap(a) for a in c.get("args") or []]
        c["env"] = {k: swap(v) for k, v in (c.get("env") or {}).items()}
        if c.get("log"):
            c["log"] = swap(c["log"])
    return c


def set_arg(args: list, spec: str) -> list:
    """'--tp 2' sets (or adds) an argument with its value; '--flag' alone adds a bare one."""
    parts = spec.split(None, 1)
    key, val = parts[0], (parts[1] if len(parts) > 1 else None)
    out = list(args)
    if key in out:
        i = out.index(key)
        if val is not None and i + 1 < len(out):
            out[i + 1] = val
        return out
    return out + ([key] if val is None else [key, val])


def drop_arg(args: list, key: str) -> list:
    """Removes an argument and its value (the next word, unless that is another --argument)."""
    out, i = [], 0
    while i < len(args):
        if args[i] == key:
            i += 2 if i + 1 < len(args) and not str(args[i + 1]).startswith("--") else 1
            continue
        out.append(args[i])
        i += 1
    return out


def h(ids) -> str:
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()[:12]


def commit_of(tree: Path) -> str:
    r = subprocess.run(["git", "-C", str(tree), "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True)
    if r.returncode == 0 and r.stdout.strip():
        return r.stdout.strip()
    bid = tree / "BUILD_ID"
    return bid.read_text().strip()[:8] if bid.is_file() else "?"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tree", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--gpus", required=True, help="0 or 0,1,2 (as nvidia-smi numbers them)")
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--env", action="append", default=[], metavar="K=V")
    ap.add_argument("--arg", action="append", default=[], metavar="'--name value'")
    ap.add_argument("--drop", action="append", default=[], metavar="--name")
    ap.add_argument("--label", default="")
    ap.add_argument("--results", default=str(Path.home() / "maya-ci" / "results.tsv"))
    ap.add_argument("--logs", default=str(Path.home() / "maya-ci" / "logs"))
    ap.add_argument("--keep-learned", action="store_true")
    a = ap.parse_args()

    tree = Path(a.tree).resolve()
    sys.path[:0] = [str(tree), str(tree / "tools")]
    import maya_bench as MB            # (the build's own: the GEN / DONE contract and its start command)
    import strata_tokenizer as ST

    cfg = retarget(json.loads(Path(a.config).read_text()), tree)
    gpus = [int(x) for x in a.gpus.split(",") if x.strip() != ""]
    cfg["gpu"] = gpus
    args = set_arg(cfg.get("args") or [], f"--max-context {a.ctx}")
    for spec in a.arg:
        args = set_arg(args, spec)
    for key in a.drop:
        args = drop_arg(args, key)
    cfg["args"] = args
    extra = dict(e.split("=", 1) for e in a.env)
    cfg["env"] = {**(cfg.get("env") or {}), **extra}
    if not Path(cfg["exe"]).is_file():
        print(f"T1 FAIL: no engine binary {cfg['exe']}")
        return 2

    stamp = time.strftime("%Y%m%d-%H%M%S")
    label = a.label or Path(a.config).stem
    logs = Path(a.logs)
    logs.mkdir(parents=True, exist_ok=True)
    run = logs / f"{stamp}-{re.sub(r'[^A-Za-z0-9._-]+', '-', label)}-g{''.join(map(str, gpus))}"
    family = family_of(cfg)
    if not a.keep_learned:
        # what a start measures on this PC once and keeps (GLM's CPU-lane timing, data/glm-cpu-cal.txt) decides where
        # experts run, and with it the answers: every build gets the box's one reference copy
        # (<results folder>/learned/, kept from the first run that measured it)
        ref = Path(a.results).parent / "learned"
        ref.mkdir(parents=True, exist_ok=True)
        for name in ("glm-cpu-cal.txt",):
            if (ref / name).is_file():
                shutil.copyfile(ref / name, tree / "data" / name)
            elif (tree / "data" / name).is_file():
                shutil.copyfile(tree / "data" / name, ref / name)
        # ... and what a GLM pack folder learns between starts (late VRAM moves, kept conversations) is set aside
        if "--glm-pack" in cfg["args"][:-1]:
            pack = Path(cfg["args"][cfg["args"].index("--glm-pack") + 1])
            for name in ("vram-late.txt", "slots"):
                if (pack / name).exists():
                    shutil.move(str(pack / name), str(run) + "." + name + ".aside")
        # the expert profile a start reads and rewrites: this run's own copy of the build's shipped one, so every run
        # starts from the same state and lanes side by side never share a file
        own = Path(str(run) + ".profile.bin")
        if "--expert-profile" in cfg["args"][:-1]:
            src = Path(cfg["args"][cfg["args"].index("--expert-profile") + 1])
            shipped = tree / "data" / src.name
            if shipped.is_file():
                shutil.copyfile(shipped, own)
            cfg["args"] = set_arg(cfg["args"], f"--expert-profile {own}")
        elif family == "deepseek" and (tree / "data" / "expert-profile-ds4.bin").is_file():
            shutil.copyfile(tree / "data" / "expert-profile-ds4.bin", own)
            cfg["args"] = cfg["args"] + ["--expert-profile", str(own)]
    cfg_file = Path(str(run) + ".json")
    cfg_file.write_text(json.dumps(cfg, indent=1))
    cmd, env = MB.start_command(tree, cfg, cfg_file)
    env = {**env, **extra}

    tdir = Path(cfg["tokenizer"])
    try:                                # Qwen4 (tokenizer.json pre "qwen4"): the build's serve/qwen4_tokenizer.py
        from serve.qwen4_tokenizer import load_tokenizer as load_qwen4_tokenizer
    except ImportError:                 # (a build from before it)
        load_qwen4_tokenizer = None
    tok = load_qwen4_tokenizer(tdir) if load_qwen4_tokenizer else None
    if tok is None:
        tok = ST.Tokenizer.from_dir(tdir)
    fmt = chat_format(family, tree, tdir)
    text = (HERE / "prompt2k.txt").read_text(encoding="utf-8")
    asks = [("short", QUESTION), ("2K", text + SUMMARY), ("code", CODE)]
    ids = [tok.encode(fmt(q), parse_special=True) for _, q in asks]
    in_hash = h([t for x in ids for t in x])

    t0 = time.time()
    rows, answers, status = [], [], "ok"
    try:
        s = MB.Session(cmd, env, cfg.get("cwd") or str(tree), Path(str(run) + ".log"))
    except RuntimeError as e:
        print(f"T1 FAIL: {e}")
        return finish(a, label, tree, gpus, extra, "-", in_hash, [], 0.0, time.time() - t0, "load-failed", run)
    load_s = s.load_s
    print(f"T1 {label}: {family} on GPU {a.gpus}, context {a.ctx}, loaded in {load_s:.0f} s", flush=True)
    try:
        for (name, _), x, n in zip(asks, ids, NEW_TOKENS):
            d, tk = s.gen(x, n)
            answers.append(tk)
            rows.append((name, len(x), d))
            print(f"  {name:5s} prompt {d['prompt']:5d} tok {MB.prompt_speed(d):7.0f} tok/s | answer {d['produced']:3d} tok "
                  f"{MB.decode_speed(d):6.1f} tok/s | drafts {d['d_acc']}/{d['d_off']} | ids {h(tk)}", flush=True)
    except RuntimeError as e:
        status = "failed: " + str(e)[:120]
        print(f"T1 FAIL: {e}")
    finally:
        s.close()
    lines = Path(str(run) + ".log").read_text(encoding="utf-8", errors="replace").splitlines()
    for ln in [ln for ln in lines if SPEED_LINE.search(ln)][-12:]:
        print("  engine: " + ln.strip()[:200])
    out_hash = h([t for x in answers for t in x]) if len(answers) == len(asks) else "-"
    Path(str(run) + ".tokens.json").write_text(json.dumps({"in": ids, "out": answers}))
    return finish(a, label, tree, gpus, extra, out_hash, in_hash, rows, load_s, time.time() - t0, status, run)


def finish(a, label, tree, gpus, extra, out_hash, in_hash, rows, load_s, wall, status, run) -> int:
    import maya_bench as MB
    dec = "/".join(f"{MB.decode_speed(d):.1f}" for _, _, d in rows) or "-"
    pp = next((f"{MB.prompt_speed(d):.0f}" for n, _, d in rows if n == "2K"), "-")
    drafts = "/".join(f"{d['d_acc']}:{d['d_off']}" for _, _, d in rows) or "-"
    line = [time.strftime("%Y-%m-%d %H:%M:%S"), label, f"{tree.name}@{commit_of(tree)}", Path(a.config).name,
            ",".join(map(str, gpus)), str(a.ctx), " ".join(f"{k}={v}" for k, v in extra.items()) or "-",
            " ".join(a.arg + ["drop:" + x for x in a.drop]) or "-", out_hash, in_hash, dec, pp, drafts,
            f"{load_s:.0f}", f"{wall:.0f}", status, run.name]
    res = Path(a.results)
    if not res.exists():
        res.write_text("when\tlabel\ttree@commit\tconfig\tgpus\tctx\tenv\targs\tids_hash\tinput_hash\t"
                       "decode_tok_s(short/2K/code)\tprompt2K_tok_s\tdrafts(acc:offered)\tload_s\twall_s\tstatus\tlog\n")
    with open(res, "a") as f:        # (one write of one line: lanes running side by side never interleave)
        f.write("\t".join(line) + "\n")
    print(f"T1 RESULT {label} | {tree.name}@{commit_of(tree)} | GPU {','.join(map(str, gpus))} | ids {out_hash} | "
          f"input {in_hash} | decode {dec} tok/s | prompt 2K {pp} tok/s | load {load_s:.0f} s, all {wall:.0f} s | {status}")
    return 0 if status == "ok" else 2


if __name__ == "__main__":
    sys.exit(main())
