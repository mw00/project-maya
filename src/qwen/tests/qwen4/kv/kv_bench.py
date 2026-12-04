#!/usr/bin/env python3
"""kv_bench.py - one engine launch (`strata --serve`), one KV format: decode / prefill speed at 4K and 32K, VRAM, and the 32K long-context check
(needle answer + teacher-forced logits of the needle answer for KL against our own fp16-KV run).  Lane Q4-KV.

usage: kv_bench.py JOBS36.jsonl LONG.jsonl OUTDIR --exe PATH --smi-idx N [--decode-n 200] -- <engine args>
Writes OUTDIR/bench.json, OUTDIR/long_L32k.tf.bin (int32 P,K; ids[P,K]; logits[P,K]; lse[P], the q4_drift layout) and prints BENCH-* lines.
Protocol: `GEN n ids` -> `T id` lines -> `DONE ...`; per request the engine's own `strata serve: prompt ... tok/s` line; STRATA_LOGITS_DUMP records of the last row per step."""
import json, os, re, signal, struct, subprocess, sys, time
import numpy as np

LINE = re.compile(r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\), (\d+) generated in (\d+) ms \(([\d.]+) tok/s\)(?:, drafts accepted (\d+) of (\d+))?")
K = 256


def read_records(path, start_off):
    recs = []
    if not os.path.exists(path):
        return recs, start_off
    with open(path, "rb") as f:
        f.seek(start_off)
        b = f.read()
    o = 0
    while o + 24 <= len(b):
        magic, T, nv, rec, pos = struct.unpack_from("<iiiiq", b, o)
        if magic != 0x53474F4C:
            break
        n = T * nv * 4
        if o + 24 + n > len(b):
            break
        recs.append((T, nv, pos, np.frombuffer(b, dtype="<f4", count=T * nv, offset=o + 24).reshape(T, nv)))
        o += 24 + n
    return recs, start_off + o


def top_k_rows(rows, k):
    P = rows.shape[0]
    ids = np.zeros((P, k), np.int32)
    lg = np.zeros((P, k), np.float32)
    lse = np.zeros(P, np.float32)
    for i in range(P):
        r = rows[i].astype(np.float64)
        part = np.argpartition(-r, k)[:k]
        order = part[np.argsort(-r[part], kind="stable")]
        ids[i], lg[i] = order, r[order]
        m = r.max()
        lse[i] = m + np.log(np.exp(r - m).sum())
    return ids, lg, lse


def smi_mem(idx):
    try:
        out = subprocess.run(["nvidia-smi", "-i", str(idx), "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        return int(out.strip().split()[0])
    except Exception:
        return -1


def main():
    argv = sys.argv[1:]
    i = argv.index("--")
    opt, eng = argv[:i], argv[i + 1:]
    jobs_path, long_path, outdir = opt[0], opt[1], opt[2]
    exe = opt[opt.index("--exe") + 1]
    smi = int(opt[opt.index("--smi-idx") + 1]) if "--smi-idx" in opt else 0
    dn = int(opt[opt.index("--decode-n") + 1]) if "--decode-n" in opt else 200
    os.makedirs(outdir, exist_ok=True)
    jobs = [json.loads(l) for l in open(jobs_path) if l.strip()]
    pool = []
    for j in jobs:
        pool += j["full_ids"]
    p00 = [j for j in jobs if j["id"] == "p00"][0]
    longs = [json.loads(l) for l in open(long_path) if l.strip()]
    dump = os.path.join(outdir, "logits_dump.bin")
    if os.path.exists(dump):
        os.unlink(dump)
    env = dict(os.environ)
    env["STRATA_LOGITS_DUMP"] = dump
    elog_path = os.path.join(outdir, "engine.log")
    elog = open(elog_path, "wb")
    p = subprocess.Popen([exe, "--serve"] + eng, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=elog, env=env, text=True, bufsize=1, start_new_session=True)
    res = {"engine_args": eng, "vram_mib": {}}
    off = 0
    try:
        t0 = time.time()
        while True:
            ln = p.stdout.readline()
            if not ln:
                print("engine ended before READY")
                return 3
            if ln.startswith("READY"):
                break
        res["ready_s"] = round(time.time() - t0, 1)
        res["vram_mib"]["ready"] = smi_mem(smi)

        def gen(ids, n):
            p.stdin.write("GEN %d %s\n" % (n, ",".join(map(str, ids))))
            p.stdin.flush()
            toks, last = [], ""
            while True:
                ln = p.stdout.readline()
                if not ln:
                    return toks, "EOF"
                if ln.startswith("T "):
                    toks.append(int(ln.split()[1]))
                elif ln.startswith("DONE") or ln.startswith("ERR"):
                    return toks, ln.strip()

        def last_line():
            time.sleep(0.3)
            txt = open(elog_path, errors="replace").read()
            ms = LINE.findall(txt)
            return ms[-1] if ms else None

        def row(m):
            pn, reused, read, read_ms, read_tps, gn, gen_ms, gen_tps, acc, tot = m
            return {"prompt": int(pn), "read": int(read), "read_ms": int(read_ms), "prefill_tps": float(read_tps), "gen": int(gn), "gen_ms": int(gen_ms),
                    "decode_tps": float(gen_tps), "acc": int(acc) if acc else None, "drafts": int(tot) if tot else None}

        gen(p00["full_ids"][:p00["cont_offset"] + 1], 8)   # warm-up
        # decode at ~126 tokens of context (3 reps)
        res["decode_short"] = []
        for r in range(3):
            _, d = gen(p00["full_ids"][:p00["cont_offset"] + 1], dn)
            m = last_line()
            if m:
                res["decode_short"].append(row(m))
                print("BENCH-decode_short", r, res["decode_short"][-1], flush=True)
        res["vram_mib"]["decode_short"] = smi_mem(smi)
        gen([pool[0], 999] + pool[2:4096], 4)   # warm-up of the prompt chunk graphs, not counted
        # per context length (4K, 32K): fresh prefill + 200 decode tokens of a summary task at that depth, VRAM, then the needle question
        for L in longs:
            tag = L["id"]
            _, d = gen(L["gen_ids"], 200)
            m = last_line()
            g = row(m) if m else {}
            res[tag + "_speed"] = g
            res["vram_mib"][tag] = smi_mem(smi)
            print("BENCH-%s-speed" % tag, g, flush=True)
            toks, d = gen(L["prompt_ids"], 24)
            m = last_line()
            rec = row(m) if m else {}
            rec["answer_ids"] = toks
            rec["done"] = d[:120]
            res[tag] = rec
            print("BENCH-%s" % tag, {k: v for k, v in rec.items() if k != "answer_ids"}, flush=True)
            recs0, off = read_records(dump, off)   # drop what the free generation wrote
            full = L["prompt_ids"] + L["answer_ids"]
            co = len(L["prompt_ids"]) - 1
            rows = len(L["answer_ids"])
            rs = []
            ok = True
            for j in range(rows):
                q = full[:co + 1 + j]
                gen(q, 1)
                time.sleep(0.01)
                recs, off = read_records(dump, off)
                cov = [r for r in recs if r[2] + r[0] == len(q)]
                if not cov:
                    print("BENCH-%s step %d: no record at position %d" % (tag, j, len(q)), flush=True)
                    ok = False
                    break
                rs.append(cov[-1][3][-1])
            if ok:
                got = np.stack(rs)
                ids, lg, lse = top_k_rows(got, K)
                with open(os.path.join(outdir, "long_%s.tf.bin" % tag), "wb") as f:
                    f.write(struct.pack("<ii", rows, K))
                    f.write(ids.tobytes()); f.write(lg.tobytes()); f.write(lse.tobytes())
                res[tag]["tf_top1_forced"] = int(sum(int(ids[j, 0]) == full[co + j + 1] for j in range(rows)))
                res[tag]["tf_rows"] = rows
            res[tag]["needle"] = L["needle"]
        res["vram_mib"]["end"] = smi_mem(smi)
        json.dump(res, open(os.path.join(outdir, "bench.json"), "w"), indent=1)
        print("BENCH-DONE")
        return 0
    finally:
        try:
            if p.poll() is None:
                p.stdin.write("QUIT\n"); p.stdin.flush(); p.stdin.close(); p.wait(60)
        except Exception:
            pass
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except Exception:
                p.kill()
            p.wait(30)
        elog.close()


sys.exit(main())
