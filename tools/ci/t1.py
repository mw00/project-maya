#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Run three greedy prompts through one maya-core process and record token hashes and timing.

The JSON config supplies family (or model_id), tokenizer, engine args and optional env.
Use --tree to select the checkout containing build/maya-core.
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
    family = (cfg.get("installer") or {}).get("family") or cfg.get("family") or cfg.get("model_id")
    if not family:
        raise ValueError("T1 requires a model family or model_id in the config")
    return {"glm": "glm53", "deepseek": "ds4"}.get(family, family)


def chat_format(family: str, source: Path):
    from maya_app.chat import get_dialect
    dialect = get_dialect(family)
    template = (source if source.is_dir() else source.parent) / "chat_template.jinja"
    template_source = template.read_text(encoding="utf-8") if template.is_file() else None

    def fmt(text):
        return dialect.render([{"role": "user", "content": text}], template_source=template_source,
                              enable_thinking=False)
    return fmt


def speed(tokens: int, milliseconds: float) -> float:
    return 1000.0 * tokens / milliseconds if milliseconds > 0 else 0.0


def retarget(cfg: dict, tree: Path) -> dict:
    """The config for the build in `tree`: every path under the config's own folder moved there."""
    src = str(cfg.get("cwd") or "").rstrip("/")
    c = json.loads(json.dumps(cfg))
    if src and Path(src) != tree:
        swap = lambda v: (str(tree) + v[len(src):]) if isinstance(v, str) and (v == src or v.startswith(src + "/")) else v  # noqa
        c["cwd"] = str(tree)
        if "tokenizer" in c:
            c["tokenizer"] = swap(c["tokenizer"])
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
    ap.add_argument("--engine", type=Path, help="Explicit maya-core executable")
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
    from maya_app.serve import EngineProcess, GenerationRequest
    from maya_app.tok import load_tokenizer

    cfg = retarget(json.loads(Path(a.config).read_text()), tree)
    gpus = [int(x) for x in a.gpus.split(",") if x.strip() != ""]
    cfg["exe"] = str(a.engine.resolve() if a.engine else tree / "build" / "maya-core")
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
    if not a.keep_learned and "--expert-profile" in args[:-1]:
        src = Path(args[args.index("--expert-profile") + 1])
        shipped = tree / "data" / src.name
        own = Path(str(run) + ".profile.bin")
        shutil.copyfile(shipped if shipped.is_file() else src, own)
        cfg["args"] = set_arg(args, f"--expert-profile {own}")
    cfg_file = Path(str(run) + ".json")
    cfg_file.write_text(json.dumps(cfg, indent=1))
    cmd = [cfg["exe"], *cfg["args"]]
    env = {**os.environ, **cfg["env"], "CUDA_VISIBLE_DEVICES": a.gpus, "HIP_VISIBLE_DEVICES": a.gpus}
    source = Path(cfg["tokenizer"])
    tok = load_tokenizer(source)
    fmt = chat_format(family, source)
    text = (HERE / "prompt2k.txt").read_text(encoding="utf-8")
    asks = [("short", QUESTION), ("2K", text + SUMMARY), ("code", CODE)]
    ids = [tok.encode(fmt(q), parse_special=True) for _, q in asks]
    in_hash = h([t for x in ids for t in x])

    t0 = time.time()
    rows, answers, status = [], [], "ok"
    load_s = 0.0
    try:
        with Path(str(run) + ".log").open("w", encoding="utf-8") as log, EngineProcess(
            cmd, env=env, cwd=tree, ready_timeout=600,
            on_stderr_line=lambda line: print(line, file=log, flush=True),
        ) as engine:
            load_s = time.time() - t0
            for (name, _), x, n in zip(asks, ids, NEW_TOKENS):
                handle = engine.generate(GenerationRequest(prompt_ids=x, max_new=n, temperature=0.0, seed=1))
                tk, done = [], None
                for event in handle.iter_events(timeout=600):
                    if event.kind == "tok" and event.token_id is not None:
                        tk.append(event.token_id)
                    elif event.kind == "done":
                        done = event.done
                    elif event.kind in ("err", "crash"):
                        raise RuntimeError(event.error or "engine failed during generation")
                if done is None or not tk:
                    raise RuntimeError(f"{name} returned no completed answer")
                answers.append(tk)
                rows.append((name, len(x), done))
                print(f"  {name:5s} prompt {done.prompt_tokens} tokens, answer {done.generated} tokens, "
                      f"{speed(done.generated, done.decode_ms):.1f} tok/s, ids {h(tk)}", flush=True)
    except (RuntimeError, OSError, TimeoutError) as e:
        status = "failed: " + str(e)[:120]
        print(f"T1 FAIL: {e}")
    lines = Path(str(run) + ".log").read_text(encoding="utf-8", errors="replace").splitlines()
    for ln in [ln for ln in lines if SPEED_LINE.search(ln)][-12:]:
        print("  engine: " + ln.strip()[:200])
    out_hash = h([t for x in answers for t in x]) if len(answers) == len(asks) else "-"
    Path(str(run) + ".tokens.json").write_text(json.dumps({"in": ids, "out": answers}))
    return finish(a, label, tree, gpus, extra, out_hash, in_hash, rows, load_s, time.time() - t0, status, run)


def finish(a, label, tree, gpus, extra, out_hash, in_hash, rows, load_s, wall, status, run) -> int:
    dec = "/".join(f"{speed(d.generated, d.decode_ms):.1f}" for _, _, d in rows) or "-"
    pp = next((f"{speed(d.prompt_tokens, d.prompt_ms):.0f}" for n, _, d in rows if n == "2K"), "-")
    drafts = "/".join(f"{d.drafts_accepted}:{d.drafts_offered}" for _, _, d in rows) or "-"
    line = [time.strftime("%Y-%m-%d %H:%M:%S"), label, f"{tree.name}@{commit_of(tree)}", Path(a.config).name,
            ",".join(map(str, gpus)), str(a.ctx), " ".join(f"{k}={v}" for k, v in extra.items()) or "-",
            " ".join(a.arg + ["drop:" + x for x in a.drop]) or "-", out_hash, in_hash, dec, pp, drafts,
            f"{load_s:.0f}", f"{wall:.0f}", status, run.name]
    res = Path(a.results)
    res.parent.mkdir(parents=True, exist_ok=True)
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
