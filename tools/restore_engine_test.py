#!/usr/bin/env python3
"""Drive the maya-ling engine directly (no server.py) to verify:
  - B: disk prefix-reuse across a restart with byte-identical token prefixes
  - A: MTP security/correctness after a disk restore (hring is NOT in the snapshot)

  build : start engine, send PREFIX, wait DONE, exit
  hit   : start engine (loads the snapshot), send PREFIX+SUFFIX, report reused/answer/MTP

Uses strata_tokenizer (the same one server.py uses) so token ids match the engine.
Engine stdout is parsed for PP (reused), T (tokens) and DONE (d_acc/d_off).
"""
import json, os, subprocess, sys, time
from pathlib import Path

MODE = sys.argv[1]
CFG = json.load(open(sys.argv[2] if len(sys.argv) > 2 else "maya-ling-restore-engine-test.json"))
TOK_DIR = CFG["tokenizer"]
PORT = CFG.get("port", 7210)

import strata_tokenizer as ST
tok = ST.Tokenizer.from_dir(TOK_DIR)

filler = ("The weather in the town was pleasant and the rivers flowed gently toward the sea. "
          "Many people walked through the market buying fruits and bread for their families. ")
needle = "REMINDER: the magic code you must remember is 8675309. "
PREFIX = "\n".join(filler * 2 for _ in range(100)) + "\n\nRead the text above carefully.\n"
SUFFIX = "\n" + needle + "\nWhat is the magic code? Answer with the 7-digit number only.\nAnswer:"
# Optional long suffix: LING_TEST_SUFFIX_FILLER=N prepends N paragraphs of filler before the needle,
# exercising a multi-thousand-token batched prefill after a restore (T >= 64 -> tiled path).
_extra = int(os.environ.get("LING_TEST_SUFFIX_FILLER", "0"))
if _extra:
    _body = ("The quarterly report describes several regional markets and their annual growth. " * 2 + "\n") * _extra
    SUFFIX = "\n" + _body + needle + "\nWhat is the magic code? Answer with the 7-digit number only.\nAnswer:"

text = PREFIX if MODE == "build" else PREFIX + SUFFIX
ids = tok.encode(text)
print(f"[test] mode={MODE} tokens={len(ids)}", flush=True)

env = os.environ.copy()
env.update(CFG.get("env", {}))
stderr_f = open(CFG.get("log", "eng.log"), "ab")
proc = subprocess.Popen([CFG["exe"]] + CFG["args"], cwd=CFG["cwd"], env=env,
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr_f,
                        text=True, bufsize=1)
try:
    ready = False
    t0 = time.time()
    while time.time() - t0 < 180:
        line = proc.stdout.readline()
        if not line:
            break
        if line.startswith("READY"):
            print("[test] engine ready:", line.strip(), flush=True)
            ready = True
            break
    if not ready:
        print("[test] engine did not become ready"); sys.exit(2)

    proc.stdin.write(f"GEN 16 temperature=0 spec=1 rid=1 {','.join(map(str, ids))}\n")
    proc.stdin.flush()

    gen_toks = []
    pp = None
    done = None
    t1 = time.time()
    while time.time() - t1 < 1800:
        line = proc.stdout.readline()
        if not line:
            break
        if line.startswith("PP "):
            fp = line.split()
            # multi: PP rid total count prompt_ms tps reused
            if len(fp) >= 7:
                pp = {"rid": int(fp[1]), "total": int(fp[2]), "reused": int(fp[6])}
            elif len(fp) >= 6:
                pp = {"total": int(fp[1]), "reused": int(fp[5])}
        elif line.startswith("T "):
            fp = line.split()
            # multi: T <rid> <tok>; single: T <tok>
            if len(fp) >= 3 and int(fp[1]) == 1:
                gen_toks.append(int(fp[2]))
            elif len(fp) == 2:
                gen_toks.append(int(fp[1]))
        elif line.startswith("DONE "):
            fp = line.split()
            # multi: DONE <rid> <produced> ... <finish> ...
            # single: DONE <produced> <total> ... <finish> ...
            finish_i = 6 if len(fp) >= 7 else (5 if len(fp) >= 6 else None)
            done = {"produced": int(fp[1]) if len(fp) > 1 else None,
                    "finish": fp[finish_i] if finish_i is not None else None}
            break
    answer = tok.decode(gen_toks)
    print(json.dumps({"mode": MODE, "pp": pp, "done": done, "answer": answer[:80],
                      "hit": "8675309" in answer, "gen_tokens": len(gen_toks)}, ensure_ascii=False), flush=True)
finally:
    try:
        proc.kill()
        proc.wait(timeout=10)
    except Exception:
        pass
    stderr_f.close()
