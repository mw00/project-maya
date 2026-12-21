#!/usr/bin/env python3
"""Quick protocol regression for the experimental NemoChonk MTP scheduler.
Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya
Run with python tests/nemochonk/test_parallel_mtp.py [path-to-maya-nemochonk].
Only a generated synthetic model, one CPU worker, no GPU or network.
"""
import os
import re
import threading
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/nemochonk"))
import make_tiny_gguf

def gen(rid, slot, ids, n, width=4, opts=""):
    prompt = ",".join(map(str, ids))
    return (f"GEN {n} rid={rid} slot={slot} temperature=0 logit_bias=31:-1000 "
            f"seed={rid} spec={width} spec_n_min={width-1} spec_min_p=0 {opts} {prompt}\n")

def run(gguf, mode, batch, pair=False):
    env = {k:v for k,v in os.environ.items() if not k.startswith(("MAYA_", "NC_"))}
    env.update(MAYA_GLM_NC_AUTO_PAIR=str(int(pair)), MAYA_GLM_NC_PAR_MTP=mode, MAYA_GLM_NC_BATCH_DECODE=str(batch), MAYA_GLM_NC_PAR_STATS="1",
               MAYA_NC_DRAFT_POLICY="0")
    cmd = [Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "build/maya-nemochonk", "--serve", "--backend", "cpu",
           "--model", gguf, "--cpu-threads", "1", "--kv", "f32", "--parallel", "4",
           "--max-context", "192", "--drafting", "mtp", "--spec-min-p", "0",
           "--eos", "31", "--prompt-cache", "8"]
    tokens, dones, lp = {}, {}, {}
    with tempfile.TemporaryFile(mode="w+t") as err:
        p = subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=err, text=True)
        watchdog = threading.Timer(35, p.kill)
        watchdog.start()
        try:
            def read():
                line = p.stdout.readline()
                assert line and not line.startswith("ERR"), (line, mode)
                return line.split()

            def send(lines):
                p.stdin.write(lines)
                p.stdin.flush()

            def receive(rids, stop=None):
                pending = set(rids)
                while pending:
                    a = read()
                    if a[0] not in ("DONE", "PP", "LP", "T"):
                        continue
                    rid = int(a[1])
                    assert rid in pending, a
                    if a[0] == "T":
                        tokens.setdefault(rid, []).append(int(a[2]))
                        if rid == stop and len(tokens[rid]) == 2:
                            send(f"STOP {rid}\n")
                    elif a[0] == "LP":
                        lp.setdefault(rid, []).append(int(a[2]))
                    elif a[0] == "DONE":
                        assert int(a[2]) == len(tokens.get(rid, [])), a
                        dones[rid] = a
                        pending.remove(rid)

            info = []
            while True:
                a = read()
                if a[0] == "READY":
                    assert "multi=4" in a, a
                    break
                info.extend(a)
            assert f"mtp={int(mode != 'off')}" in info, info

            # A single request with capacity for four, then four different widths.
            A, B = [1,2,3,4,5], [1,9,6,7,8]
            send(gen(10,0,A,14,4))
            receive([10])
            send(gen(11,0,A,14,4,"logprobs=0") +
                 gen(12,1,B,9,2,"starts=6,8 logprobs=2") +
                 gen(13,2,[2,5,6],7,1,"spec_mtp=0") +
                 gen(14,3,[6,7,8],12,3,"think_end=29 think_budget=0"))
            receive([11,12,13,14])
            assert tokens[10] == tokens[11] == lp[11]
            assert tokens[12] == lp[12] and tokens[12][:2] == [6,8]
            assert tokens[14][0] == 29
            # Extend the first conversation through a previously verified prefix.
            send(gen(15,0,A+tokens[11]+[8,9],7,4))
            receive([15])
            assert int(dones[15][9]) >= len(A)+len(tokens[11])-1, dones[15]
            # Cancel after decoding starts; the other rid must finish uninterrupted.
            send(gen(16,1,B,96,4) + gen(17,2,A,14,3))
            receive([16,17], stop=16)
            assert dones[16][6] == "cancel" and 2 <= len(tokens[16]) < 96, dones[16]
            assert tokens[17] == tokens[10]
            # Reuse the cancelled slot for another request; also test end/length cases.
            send(gen(18,1,A,14,4) + gen(19,3,A,1,2))
            receive([18,19])
            assert tokens[18] == tokens[10] and tokens[19] == tokens[10][:1]
            send(gen(20,0,A,12,4,f"stop_ids={tokens[10][0]}"))
            receive([20])
            assert dones[20][6] == "stop" and tokens[20] == tokens[10][:1]
            send("QUIT\n")
            status = p.wait(timeout=3)
            assert status == 0, status
        finally:
            watchdog.cancel()
            watchdog.join()
            if p.poll() is None:
                p.kill()
                p.wait()
            err.seek(0)
            log = err.read()
            if sys.exc_info()[0]:
                print(log[-2000:], file=sys.stderr)
        stats = {int(m.group(1)):dict(re.findall(r"(\w+)=(\d+)", m.group(0)))
                 for m in re.finditer(r"MAYA_GLM_NC_PAR_MTP rid=(\d+).*", log)}
        if mode == "off":
            assert not stats
        else:
            assert int(stats[10]["offered"]) > 0 and 13 not in stats, stats
            if mode in ("solo", "auto") and not pair:
                assert int(stats[11]["plain_rounds"]) > 0, stats
            if mode == "multi":
                assert all(int(stats[r]["offered"]) > 0 for r in [11,12,14]), stats
        print("PASS", mode, "batch", batch, "offered", sum(int(s["offered"]) for s in stats.values()),
              "rollbacks", sum(int(s["rollbacks"]) for s in stats.values()), "reuse", dones[15][9])
        del tokens[16]
        return tokens

if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable assertions")
    with tempfile.TemporaryDirectory(prefix="nc-par-") as d:
        model = Path(d) / "tiny_mtp.gguf"
        make_tiny_gguf.write_tiny_gguf(model, seed=0, mtp=True)
        reference = run(model, "off", 0)
        for mode, batch in [("solo",0), ("multi",0), ("multi",1), ("auto",1)]:
            result = run(model, mode, batch)
            assert result == reference, (mode, batch, result, reference)
        assert run(model,"auto",1,True) == reference
        print("PASS exact token equality against baseline for all 10 completed requests per mode")
